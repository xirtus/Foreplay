//! The head of an ape or a monkey, grown from distances. Its numbers are
//! places marked on photographs of many animals and solved into one shape.
//!
//! Millimetres. The middle between both pupils is nought, `x` runs out to the
//! left of the animal, `y` up, `z` ahead.

use crate::coat::smooth;
use crate::shape::{cut, egg, flow, join, limb, noise};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};

/// Where the marked places of one kind lie, and how its flesh is spread.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    /// Middle of the eyeball, its radius, and half the height of the opening
    /// above and below the pupil.
    pub eye: Vec3,
    pub ball: f32,
    pub open: [f32; 2],
    /// Corners of the eye, at the nose and outside.
    pub corners: [Vec2; 2],
    /// The bar over the eyes: middle, highest place, outer end; thickness.
    pub brow: [Vec3; 3],
    pub brow_thick: [f32; 3],
    /// Bridge, from between the eyes to the top of the nose.
    pub bridge: [Vec3; 2],
    pub bridge_thick: [f32; 2],
    /// Pad of the nose: its tip, one wing, the rim below; radii.
    pub nose: [[Vec3; 2]; 3],
    /// How sharply the pad stands off the face.
    pub nose_soft: f32,
    /// A nostril: middle, radii, and turn in the plane of the face and down.
    pub nostril: [Vec3; 2],
    pub nostril_turn: [f32; 2],
    /// The mouth: middle of the slit, its corner.
    pub mouth: [Vec3; 2],
    /// Round forms of the face and skull, softly joined: middle, radii, how
    /// softly. Those off the middle are there on both sides.
    pub forms: &'static [[Vec3; 3]],
    /// Limbs of flesh: ends, then both radii and softness.
    pub bars: &'static [[Vec3; 3]],
    /// The ear: root, height and width, how far it stands off.
    pub ear: Vec3,
    pub ear_size: Vec2,
    pub ear_out: f32,
    /// How deep the wrinkles are.
    pub folds: f32,
}

/// A valley at every whole number, 1 at its floor.
fn fold(u: f32, sharp: f32) -> f32 {
    (1.0 - (u * std::f32::consts::PI).sin().abs()).powf(sharp)
}

impl Head {
    /// Both sides as one, without a crease in the middle.
    fn half(p: Vec3) -> Vec3 {
        vec3((p.x * p.x + 0.6).sqrt() - 0.6, p.y, p.z)
    }

    /// Where the lips meet, `x` out.
    #[must_use]
    pub fn lips(&self, x: f32) -> f32 {
        let [a, b] = self.mouth;
        let t = x / b.x;
        a.y + (b.y - a.y) * t * t + 1.6 * (t * 4.0).cos() * (1.0 - t).max(0.0)
    }

    /// Out along the gaze.
    #[must_use]
    pub fn gaze(&self) -> Vec3 {
        vec3(0.10, -0.02, 1.0).normalize()
    }

    /// Where a place lies in the opening of the eye: 1 on its rim.
    #[must_use]
    pub fn slit(&self, m: Vec3) -> f32 {
        let q = vec2(m.x, m.y) - self.eye.truncate();
        let [a, b] = self.corners;
        let (a, b) = (a - self.eye.truncate(), b - self.eye.truncate());
        // The line from corner to corner, and an arc over and under it.
        let t = ((q.x - a.x) / (b.x - a.x)).clamp(-0.6, 1.6);
        let base = a.y + (b.y - a.y) * t;
        let h = if q.y > base { self.open[0] - base } else { self.open[1] + base };
        let u = (2.0 * t - 1.0).abs();
        let v = (q.y - base).abs() / h.max(1.0);
        (u.powf(2.1) + v.powf(1.7)).powf(1.0 / 1.9)
    }

    /// The ear, `q` from its root: back edge rolled over, a hollow within.
    fn ear(&self, m: Vec3) -> f32 {
        let (h, w) = (self.ear_size.x * 0.5, self.ear_size.y * 0.5);
        let turn = Quat::from_rotation_y(-self.ear_out) * Quat::from_rotation_x(0.12);
        let q = turn.inverse() * (m - self.ear);
        // Now z runs ahead, y up, x out of the head.
        let far = q.length() - 1.5 * h;
        if far > 12.0 {
            return far;
        }
        let e = vec2(-q.z / w, q.y / h);
        let e = vec2(e.x, e.y * (1.0 + 0.18 * e.x) - 0.06);
        let r = e.length().max(1e-3);
        let a = e.y.atan2(e.x);
        // Height of the shell over the head, a bowl with a rolled rim.
        let up = 7.0 * smooth(1.2, -0.9, a.cos().mul_add(-r, 0.0)) + 5.0 * r * r * smooth(-1.0, 0.4, a.cos());
        let sheet = |lift: f32, thick: f32| (q.x - lift).abs() - thick;
        let edge = (r - 1.0) * w * 0.8;
        let mut d = sheet(up, 1.9).max(edge);
        // The rim, from the front over the top and down the back.
        let ring = vec2((r - 0.90) * w * 0.85, q.x - up - 1.6).length() - 2.7 * smooth(-2.9, -1.6, a.min(a));
        d = join(d, ring, 2.0);
        // The inner fold.
        let inner = vec2((r - 0.60) * w * 0.9, q.x - up - 0.8).length() - 1.7 * smooth(0.9, -0.2, a.cos().mul_add(-1.0, 0.0));
        d = join(d, inner, 2.2);
        // The flap before the hole, and the lobe.
        d = join(d, egg(q - vec3(3.0, -0.22 * h, 0.78 * w), vec3(4.0, 6.5, 5.0)), 3.0);
        d = join(d, egg(q - vec3(4.0, -0.86 * h, 0.05 * w), vec3(3.6, 6.0, 6.0)), 4.0);
        cut(d, egg(q - vec3(0.0, -0.16 * h, 0.42 * w), vec3(9.0, 6.0, 4.5)), 2.5)
    }

    /// Flesh of the head before anything is cut into it.
    fn flesh(&self, m: Vec3) -> f32 {
        let mut d = f32::MAX;
        for [at, r, k] in self.forms {
            d = join(d, egg(m - *at, *r), k.x);
        }
        for [a, b, k] in self.bars {
            d = join(d, limb(m, *a, *b, k.x, k.y), k.z);
        }
        d
    }

    /// Distance to the skin.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let m = Self::half(p);
        let mut d = self.flesh(m);
        let face = m.z > self.eye.z - 60.0 && d < 40.0;
        if face {
            d = self.face(p, m, d);
        }
        if (m - self.ear).length() < 1.6 * self.ear_size.x {
            // The hollow behind it.
            d = join(d, self.ear(m), 4.0);
        }
        d
    }

    fn face(&self, p: Vec3, m: Vec3, mut d: f32) -> f32 {
        let e = m - self.eye;
        let slit = self.slit(m);
        // The eye lies deep under the bar.
        let socket = egg(e - vec3(1.0, 2.0, 24.5), vec3(1.95, 1.35, 1.32) * self.ball);
        d = cut(d, socket, 9.0);
        d = join(d, limb(m, self.bridge[0], self.bridge[1], self.bridge_thick[0], self.bridge_thick[1]), 12.0);
        let [a, b, c] = self.brow;
        let [ra, rb, rc] = self.brow_thick;
        let bar = join(limb(m, a, b, ra, rb), limb(m, b, c, rb, rc), 6.0);
        d = join(d, bar, 9.0);

        // The nose.
        let mut pad = f32::MAX;
        for [at, r] in self.nose {
            pad = join(pad, egg(m - at, r), 9.0);
        }
        d = join(d, pad, self.nose_soft);
        let [at, r] = self.nostril;
        let turn = Quat::from_rotation_z(self.nostril_turn[0]) * Quat::from_rotation_x(self.nostril_turn[1]);
        let q = turn.inverse() * (m - at);
        // Rounder outside, drawn to a point towards the middle.
        let q = vec3(q.x, q.y * (1.0 + 0.25 * smooth(4.0, -10.0, q.x)), q.z);
        d = cut(d, egg(q, r), 4.5);

        d = self.wrinkles(p, m, d, slit, pad);

        // Lips: a rolled edge on both sides of a thin gap.
        let [mid, end] = self.mouth;
        let gap = m.y - self.lips(m.x) + 0.8 * noise(p * 0.06);
        let there = smooth(end.x * 1.16, end.x * 0.80, m.x) * smooth(end.z - 26.0, end.z - 6.0, m.z);
        let k = 0.045 * end.x;
        let roll = (-((gap - 2.0 * k) / (1.6 * k)).powi(2)).exp() + 1.1 * (-((gap + 2.2 * k) / (1.9 * k)).powi(2)).exp();
        d -= 0.75 * k * roll * there;
        let wide = 0.55 * smooth(end.x * 1.04, end.x * 0.7, m.x) + 0.1;
        let slot = (gap.abs() - wide).max(m.x - end.x * 1.04).max(mid.z - 75.0 - m.z);
        d = cut(d, slot.max(-d - 8.0), 2.6);

        // Lids: skin over the ball, open in an almond; what is left of the
        // hole beyond the ball is the wet corner.
        let near = e.length();
        if near < 3.2 * self.ball {
            // Thick lids: a full band along each rim, a crease behind it.
            let over = smooth(-3.0, 3.0, e.y);
            let wide = 0.30 + 0.12 * over;
            let band = (-((slit - 1.06 - wide * 0.55) / (wide * 0.62)).powi(2)).exp();
            let crease = (-((slit - 1.18 - wide * 1.6) / 0.10).powi(2)).exp();
            let thick = 1.9 + 1.5 * band - 1.3 * crease * (0.6 + 0.4 * over);
            d = join(d, near - (self.ball + thick), 5.0);
            let hole = ((slit - 1.0) * 5.0).max(-e.z);
            d = cut(d, hole.max(-(near - self.ball + 1.5)), 2.4);
            // Tears stand in the corner between lid and ball.
            d = join(d.max(self.ball - 0.4 - near), near - self.ball + 0.22, 1.3);
        }
        d
    }

    /// Folds of the skin, as heights that are taken off the flesh.
    fn wrinkles(&self, p: Vec3, m: Vec3, d: f32, slit: f32, pad: f32) -> f32 {
        let e = m - self.eye;
        let size = self.ball / 12.5;
        let w = flow(p * 0.045 / size);
        let fine = flow(p * 0.16 / size);
        let off = |a: f32| smooth(1.0, 6.0, pad) * a;
        // Rings of loose skin round the eye, deepest under it.
        let ring = smooth(1.55, 2.0, slit) * smooth(4.2, 2.0, slit);
        let under = 0.65 + 0.5 * smooth(2.0, -8.0, e.y);
        let u = slit * 1.9 + 0.75 * w.x + 0.30 * fine.x;
        let mut deep = 1.35 * fold(u, 2.0) * ring * under * (0.6 + 0.7 * w.y);
        deep += 0.45 * fold(u * 2.3 + 0.4 + 0.5 * fine.y, 1.6) * ring * (0.5 + 0.8 * fine.z).max(0.0);
        // Lines that run from the inner corner down and out over the cheek.
        let cheek = smooth(6.0, -10.0, e.y) * smooth(-75.0, -35.0, e.y) * smooth(-52.0, -34.0, e.z) * smooth(8.0, 18.0, m.x);
        let v = (e.y + 0.55 * (m.x - self.eye.x) + 9.0 * w.y) / (6.2 * size) + 0.25 * fine.y;
        deep += off(0.75 * fold(v, 2.4) * cheek * (0.6 + 0.5 * w.z));
        // Across the bridge.
        let bridge = smooth(24.0, 10.0, m.x) * smooth(18.0, 4.0, e.y) * smooth(self.bridge[1].y - 8.0, self.bridge[1].y + 14.0, m.y);
        let v = (m.y + 0.35 * m.x + 7.0 * w.x) / (6.8 * size) + 0.25 * fine.z;
        deep += off(0.85 * fold(v, 2.2) * bridge * (0.65 + 0.6 * w.y));
        // Upright cracks towards the lips.
        let over = m.y - self.lips(m.x);
        let lip = smooth(26.0 * size, 5.0, over.abs()) * smooth(self.mouth[1].z - 20.0, self.mouth[1].z, m.z);
        let v = (p.x + 5.0 * w.z) / (5.4 * size) + 0.30 * fine.x;
        deep += off(0.65 * fold(v, 3.0) * lip * (0.55 + 0.6 * w.x));
        // Everywhere a little uneven.
        d + self.folds * deep + 0.35 * fine.x * fine.y + 0.5 * w.x * w.z
    }

    /// Whether skin lies bare here: 1 on the face, 0 in the coat.
    #[must_use]
    pub fn local(&self, p: Vec3) -> Vec3 {
        Self::half(p)
    }
}

const fn f(at: [f32; 3], r: [f32; 3], k: f32) -> [Vec3; 3] {
    [vec3(at[0], at[1], at[2]), vec3(r[0], r[1], r[2]), vec3(k, 0.0, 0.0)]
}

const fn b(a: [f32; 3], b: [f32; 3], ra: f32, rb: f32, k: f32) -> [Vec3; 3] {
    [vec3(a[0], a[1], a[2]), vec3(b[0], b[1], b[2]), vec3(ra, rb, k)]
}

/// A grown male mountain gorilla.
pub const GORILLA: Head = Head {
    eye: vec3(36.0, 0.0, -11.5),
    ball: 12.5,
    open: [7.3, 5.9],
    corners: [vec2(21.0, -3.5), vec2(50.5, 0.5)],
    brow: [vec3(0.0, 27.0, 0.0), vec3(40.0, 29.0, 2.0), vec3(69.0, 15.0, -14.0)],
    brow_thick: [13.0, 11.5, 12.0],
    bridge: [vec3(0.0, 2.0, -9.0), vec3(0.0, -52.0, 22.0)],
    bridge_thick: [10.5, 16.0],
    nose: [
        [vec3(0.0, -66.0, 40.0), vec3(17.0, 19.0, 18.0)],
        [vec3(24.5, -79.0, 34.0), vec3(19.0, 25.0, 23.0)],
        [vec3(11.0, -99.0, 42.0), vec3(24.0, 11.0, 20.0)],
    ],
    nose_soft: 4.0,
    nostril: [vec3(17.5, -80.0, 55.0), vec3(14.0, 9.5, 19.0)],
    nostril_turn: [0.42, 0.10],
    mouth: [vec3(0.0, -143.0, 57.0), vec3(51.0, -141.0, 36.0)],
    forms: &[
        // Brain case, crest and the temples' muscles.
        f([0.0, 45.0, -95.0], [76.0, 68.0, 92.0], 1.0),
        f([38.0, 72.0, -104.0], [60.0, 66.0, 82.0], 30.0),
        f([42.0, 26.0, -52.0], [40.0, 34.0, 40.0], 24.0),
        // Under the eyes.
        f([30.0, -34.0, -20.0], [30.0, 32.0, 25.0], 14.0),
        // Cheekbones.
        f([58.0, -30.0, -24.0], [32.0, 30.0, 30.0], 22.0),
        // Muzzle, upper lip, chin.
        f([0.0, -88.0, 0.0], [52.0, 58.0, 48.0], 26.0),
        f([14.0, -124.0, 22.0], [44.0, 30.0, 36.0], 18.0),
        f([0.0, -166.0, 14.0], [40.0, 30.0, 34.0], 16.0),
        // The chewing muscle.
        f([74.0, -62.0, -62.0], [27.0, 58.0, 44.0], 28.0),
    ],
    bars: &[
        b([0.0, 75.0, -62.0], [0.0, 128.0, -125.0], 40.0, 40.0, 30.0),
        b([0.0, 128.0, -125.0], [0.0, 60.0, -185.0], 40.0, 52.0, 30.0),
        b([68.0, -22.0, -28.0], [94.0, 12.0, -88.0], 20.0, 18.0, 24.0),
        b([26.0, -160.0, 2.0], [76.0, -104.0, -76.0], 28.0, 28.0, 26.0),
        b([0.0, -120.0, -60.0], [0.0, -60.0, -150.0], 62.0, 90.0, 40.0),
    ],
    ear: vec3(96.0, 40.0, -97.0),
    ear_size: vec2(48.0, 32.0),
    ear_out: 0.20,
    folds: 1.0,
};
