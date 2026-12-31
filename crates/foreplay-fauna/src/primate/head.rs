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
    /// How big the face is beside a gorilla's.
    pub scale: f32,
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
    /// How softly it goes over into the forehead.
    pub brow_soft: f32,
    /// Bridge, from between the eyes to the top of the nose.
    pub bridge: [Vec3; 2],
    pub bridge_thick: [f32; 2],
    /// Pad of the nose: its tip, one wing, the rim below; radii.
    pub nose: [[Vec3; 2]; 3],
    /// How sharply the pad stands off the face.
    pub nose_soft: f32,
    /// The crease round the pad: middle and radii, from the front.
    pub shield: [Vec2; 2],
    /// A nostril: middle, radii, and turn in the plane of the face, down, and
    /// out to the side.
    pub nostril: [Vec3; 2],
    pub nostril_turn: [f32; 3],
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
    /// Ribbed swellings along the nose: upper and lower end, and thickness.
    pub swell: Option<([Vec3; 2], f32)>,
    /// How deep the wrinkles are.
    pub folds: f32,
    /// How thick the rims of the lids are.
    pub rims: f32,
}

/// A valley at every whole number, 1 at its floor.
fn fold(u: f32, sharp: f32) -> f32 {
    (1.0 - (u * std::f32::consts::PI).sin().abs()).powf(sharp)
}

impl Head {
    /// Both sides as one, without a crease in the middle.
    fn half(p: Vec3) -> Vec3 {
        vec3((p.x * p.x + 0.09).sqrt() - 0.3, p.y, p.z)
    }

    /// Where the lips meet, `x` out.
    #[must_use]
    pub fn lips(&self, x: f32) -> f32 {
        let [a, b] = self.mouth;
        let t = x / b.x;
        a.y + (b.y - a.y) * t * t + 1.6 * self.scale * (t * 4.0).cos() * (1.0 - t).max(0.0)
    }

    /// How far above the line between the lips; `m` is the same place on the left.
    pub(super) fn gap(&self, p: Vec3, m: Vec3) -> f32 {
        m.y - self.lips(m.x) + 0.8 * self.scale * noise(p * 0.06 / self.scale)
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
        // Counted as if it were the gorilla's.
        let k = self.ear_size.x / 48.0;
        let (h, w) = (h / k, w / k);
        let q = turn.inverse() * (m - self.ear) / k;
        // Now z runs ahead, y up, x out of the head.
        let far = q.length() - 1.5 * h;
        if far > 12.0 {
            return far * k;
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
        cut(d, egg(q - vec3(0.0, -0.16 * h, 0.42 * w), vec3(9.0, 6.0, 4.5)), 2.5) * k
    }

    /// Flesh of the head before anything is cut into it.
    pub(super) fn bulk(&self, m: Vec3) -> f32 {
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
        let mut d = self.bulk(m);
        let face = m.z > self.eye.z - 60.0 * self.scale && d < 40.0 * self.scale;
        if face {
            d = self.face(p, m, d);
        }
        if (m - self.ear).length() < 1.6 * self.ear_size.x {
            // The hollow behind it.
            d = join(d, self.ear(m), 4.0 * self.scale);
        }
        d
    }

    fn face(&self, p: Vec3, m: Vec3, mut d: f32) -> f32 {
        let e = m - self.eye;
        let slit = self.slit(m);
        let (k, lid) = (self.scale, self.ball / 12.5);
        // The eye lies deep under the bar.
        let wide = 0.60 + 0.40 * self.rims;
        let socket = egg(e - vec3(0.08, 0.16, 1.96) * self.ball, vec3(1.95 * wide, 1.35 * wide, 1.32) * self.ball);
        d = cut(d, socket, 9.0 * lid);
        d = join(d, limb(m, self.bridge[0], self.bridge[1], self.bridge_thick[0], self.bridge_thick[1]), (32.0 - 20.0 * self.rims) * k);
        let [a, b, c] = self.brow;
        let [ra, rb, rc] = self.brow_thick;
        let bar = join(limb(m, a, b, ra, rb), limb(m, b, c, rb, rc), 6.0 * k);
        d = join(d, bar, self.brow_soft);

        // The nose.
        let mut pad = f32::MAX;
        for [at, r] in self.nose {
            pad = join(pad, egg(m - at, r), 9.0 * k);
        }
        d = join(d, pad, self.nose_soft);
        // The pad is a shield: a crease runs round it, open below.
        let [mid, size] = self.shield;
        // No compass drew it: it wavers, and is narrower at the top.
        let bent = flow(p * 0.035 / k).truncate() * 3.4 * k + flow(p * 0.12 / k).truncate() * 0.9 * k;
        let from = m.truncate() - mid;
        let ring = ((from + vec2(0.22 * from.x * smooth(-0.1, 1.0, from.y / size.y), 0.0) + bent) / size).length();
        let sharp = smooth(0.85, 1.0, k);
        d += (1.7 + 0.7 * sharp) * k * smooth(0.6, 0.72, k) * (-((ring - 1.0) / (0.075 - 0.015 * sharp)).powi(2)).exp() * (1.0 - 0.5 * sharp * (0.5 + noise(p * 0.05 / k)).clamp(0.0, 1.0)) * smooth(mid.y - 0.75 * size.y, mid.y - 0.2 * size.y, m.y) * (1.0 - 0.8 * smooth(mid.y + 0.45 * size.y, mid.y + 0.9 * size.y, m.y)) * smooth(-20.0 * k, 0.0, m.z);
        let [at, r] = self.nostril;
        let turn = Quat::from_rotation_y(self.nostril_turn[2]) * Quat::from_rotation_z(self.nostril_turn[0]) * Quat::from_rotation_x(self.nostril_turn[1]);
        let q = turn.inverse() * (m - at);
        // Rounder outside, drawn to a point towards the middle.
        let q = vec3(q.x, q.y * (1.0 + 0.25 * smooth(0.3 * r.x, -0.7 * r.x, q.x)), q.z);
        d = cut(d, egg(q, r), 4.5 * k);
        if let Some(([a, b], thick)) = self.swell {
            // Ribs run along it, one beside the other.
            let long = b - a;
            let t = ((m - a).dot(long) / long.length_squared()).clamp(0.0, 1.0);
            let off = m - a - long * t;
            let across = long.cross(Vec3::Z).normalize_or(Vec3::X);
            let u = off.dot(across) / thick * (1.0 + 0.35 * (0.5 - t)) + 0.42 * (t * std::f32::consts::PI).sin() + 0.10 * noise(p * 0.08);
            let there = smooth(1.5, 1.1, off.length() / thick) * smooth(-0.02, 0.06, (m - a).dot(long) / long.length_squared()) * smooth(1.0, 0.9, t);
            d += 0.24 * thick * fold(u * 1.7, 2.6) * there;
        }

        d = self.wrinkles(p, m, d, slit, pad);

        // Lips: a rolled edge on both sides of a thin gap.
        let [mid, end] = self.mouth;
        let gap = self.gap(p, m);
        let there = smooth(end.x * 1.16, end.x * 0.80, m.x) * smooth(end.z - 26.0 * k, end.z - 6.0 * k, m.z);
        let lip = 0.045 * end.x;
        let roll = (-((gap - 2.0 * lip) / (1.6 * lip)).powi(2)).exp() + 1.1 * (-((gap + 2.2 * lip) / (1.9 * lip)).powi(2)).exp();
        d -= 0.38 * lip * roll * there * (0.3 + 0.7 * self.rims);
        let wide = (0.55 * smooth(end.x * 1.04, end.x * 0.7, m.x) + 0.1) * k.max(0.4);
        let slot = (gap.abs() - wide).max(m.x - end.x * 1.04).max(mid.z - 75.0 * k - m.z);
        d = cut(d, slot.max(-d - 8.0 * k), 2.6 * k);

        // Lids: skin over the ball, open in an almond; what is left of the
        // hole beyond the ball is the wet corner.
        let near = e.length();
        if near < 3.2 * self.ball {
            // Thick lids: a full band along each rim, a crease behind it.
            let over = smooth(-3.0 * lid, 3.0 * lid, e.y);
            let wide = 0.30 + 0.12 * over;
            let band = (-((slit - 1.06 - wide * 0.55) / (wide * 0.62)).powi(2)).exp();
            let crease = (-((slit - 1.18 - wide * 1.6) / 0.10).powi(2)).exp();
            let thick = 1.9 - 1.0 * (1.0 - self.rims) + self.rims * (1.5 * band - 1.3 * crease * (0.6 + 0.4 * over));
            d = join(d, near - (self.ball + thick * lid), (9.0 - 4.0 * self.rims) * lid);
            let hole = ((slit - 1.0) * 5.0 * lid).max(-e.z);
            d = cut(d, hole.max(-(near - self.ball + 1.5 * lid)), 2.4 * lid);
            // Tears stand in the corner between lid and ball.
            d = join(d.max(self.ball - 0.4 * lid - near), near - self.ball + 0.22 * lid, 1.3 * lid);
        }
        d
    }

    /// Folds of the skin, as heights that are taken off the flesh.
    fn wrinkles(&self, p: Vec3, m: Vec3, d: f32, slit: f32, pad: f32) -> f32 {
        // Counted as if the face were the gorilla's.
        let k = self.scale;
        let (p, m, pad) = (p / k, m / k, pad / k);
        let e = m - self.eye / k;
        let size = 1.0;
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
        let v = (e.y + 0.55 * (m.x - self.eye.x / k) + 9.0 * w.y) / (6.2 * size) + 0.25 * fine.y;
        deep += off(0.75 * fold(v, 2.4) * cheek * (0.6 + 0.5 * w.z));
        // Across the bridge.
        let bridge = smooth(24.0, 10.0, m.x) * smooth(18.0, 4.0, e.y) * smooth(self.bridge[1].y / k - 8.0, self.bridge[1].y / k + 14.0, m.y);
        let v = (m.y + 0.35 * m.x + 7.0 * w.x) / (6.8 * size) + 0.25 * fine.z;
        deep += off(0.85 * fold(v, 2.2) * bridge * (0.65 + 0.6 * w.y));
        // Upright cracks towards the lips.
        let over = m.y - self.lips(m.x * k) / k;
        let lip = smooth(26.0 * size, 5.0, over.abs()) * smooth(self.mouth[1].z / k - 20.0, self.mouth[1].z / k, m.z);
        let v = (p.x + 5.0 * w.z) / (5.4 * size) + 0.30 * fine.x;
        deep += off(0.65 * fold(v, 3.0) * lip * (0.55 + 0.6 * w.x));
        // Everywhere a little uneven.
        d + k * (self.folds * deep + 0.35 * fine.x * fine.y + 0.5 * w.x * w.z)
    }

    /// The left half stands for both.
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
    scale: 1.0,
    swell: None,
    eye: vec3(36.0, 0.0, -11.5),
    ball: 11.8,
    open: [5.2, 5.4],
    corners: [vec2(21.0, -3.5), vec2(50.5, 0.5)],
    brow: [vec3(0.0, 21.0, 6.0), vec3(38.0, 25.5, 10.0), vec3(72.0, 11.0, -11.0)],
    brow_thick: [13.5, 14.0, 11.5],
    brow_soft: 16.0,
    bridge: [vec3(0.0, 2.0, -9.0), vec3(0.0, -52.0, 22.0)],
    bridge_thick: [10.5, 16.0],
    nose: [
        [vec3(0.0, -68.0, 32.0), vec3(23.0, 20.0, 18.0)],
        [vec3(25.0, -84.0, 38.0), vec3(24.0, 29.0, 25.5)],
        [vec3(7.0, -101.0, 42.0), vec3(27.0, 17.0, 20.0)],
    ],
    nose_soft: 9.0,
    shield: [vec2(0.0, -84.0), vec2(43.0, 40.0)],
    nostril: [vec3(17.0, -80.0, 55.0), vec3(14.0, 6.6, 22.0)],
    nostril_turn: [0.60, 0.30, 0.0],
    mouth: [vec3(0.0, -143.0, 57.0), vec3(63.0, -147.0, 27.0)],
    forms: &[
        // Brain case, crest and the temples' muscles.
        f([0.0, 40.0, -102.0], [76.0, 62.0, 92.0], 1.0),
        f([40.0, 76.0, -124.0], [68.0, 72.0, 82.0], 24.0),
        f([0.0, 110.0, -178.0], [64.0, 92.0, 66.0], 34.0),
        f([50.0, 26.0, -56.0], [44.0, 38.0, 42.0], 24.0),
        // Under the eyes.
        f([30.0, -34.0, -20.0], [30.0, 32.0, 25.0], 14.0),
        // Cheekbones.
        f([58.0, -30.0, -24.0], [32.0, 30.0, 30.0], 22.0),
        // Muzzle, upper lip, chin.
        f([0.0, -88.0, 0.0], [52.0, 58.0, 48.0], 26.0),
        f([15.0, -124.0, 23.0], [46.0, 31.0, 37.0], 18.0),
        f([0.0, -172.0, 12.0], [44.0, 34.0, 36.0], 16.0),
        // The chewing muscle.
        f([94.0, -52.0, -66.0], [38.0, 74.0, 52.0], 30.0),
    ],
    bars: &[
        // The forehead goes up behind the brow without a step.
        b([0.0, 36.0, -22.0], [58.0, 30.0, -38.0], 19.0, 16.0, 20.0),
        b([20.0, 64.0, -60.0], [22.0, 92.0, -96.0], 42.0, 42.0, 22.0),
        b([30.0, 136.0, -178.0], [36.0, 66.0, -222.0], 58.0, 66.0, 30.0),
        b([68.0, -22.0, -28.0], [94.0, 12.0, -88.0], 20.0, 18.0, 24.0),
        b([26.0, -162.0, 0.0], [86.0, -112.0, -76.0], 30.0, 32.0, 28.0),
        b([0.0, -120.0, -60.0], [0.0, -60.0, -150.0], 62.0, 90.0, 40.0),
    ],
    ear: vec3(108.0, 33.0, -100.0),
    ear_size: vec2(43.0, 29.0),
    ear_out: 0.28,
    folds: 1.10,
    rims: 1.0,
};

/// A grown male chimpanzee: a visor over the eyes, hardly a nose, a long
/// upper lip, ears that stand off.
pub const CHIMPANZEE: Head = Head {
    scale: 0.72,
    swell: None,
    eye: vec3(29.0, 0.0, -10.0),
    ball: 10.8,
    open: [5.6, 5.0],
    corners: [vec2(16.8, -3.5), vec2(40.5, 0.0)],
    brow: [vec3(0.0, 20.0, 0.0), vec3(30.0, 25.0, 2.0), vec3(55.0, 13.0, -14.0)],
    brow_thick: [9.0, 8.5, 7.5],
    brow_soft: 9.0,
    bridge: [vec3(0.0, 0.0, -10.0), vec3(0.0, -29.0, 6.0)],
    bridge_thick: [8.0, 9.5],
    nose: [
        [vec3(0.0, -38.0, 11.0), vec3(13.0, 11.0, 11.0)],
        [vec3(10.5, -45.0, 12.0), vec3(10.0, 9.5, 13.0)],
        [vec3(3.0, -52.0, 18.0), vec3(12.0, 7.0, 11.0)],
    ],
    nose_soft: 8.0,
    shield: [vec2(0.0, -46.0), vec2(20.0, 13.5)],
    nostril: [vec3(7.6, -47.0, 27.0), vec3(7.4, 4.3, 13.0)],
    nostril_turn: [0.72, 0.25, 0.0],
    mouth: [vec3(0.0, -100.0, 46.0), vec3(41.0, -91.0, 18.0)],
    forms: &[
        f([0.0, 14.0, -76.0], [63.0, 62.0, 80.0], 1.0),
        f([32.0, 14.0, -48.0], [27.0, 32.0, 36.0], 20.0),
        f([24.0, -26.0, -17.0], [23.0, 24.0, 19.0], 10.0),
        f([44.0, -20.0, -26.0], [20.0, 20.0, 24.0], 16.0),
        f([0.0, -68.0, -4.0], [36.0, 40.0, 36.0], 18.0),
        f([9.0, -82.0, 11.0], [35.0, 27.0, 35.0], 16.0),
        f([0.0, -115.0, 6.0], [33.0, 21.0, 32.0], 13.0),
        f([50.0, -48.0, -50.0], [19.0, 42.0, 36.0], 22.0),
    ],
    bars: &[
        b([0.0, 34.0, -24.0], [42.0, 26.0, -32.0], 15.0, 13.0, 16.0),
        b([50.0, -16.0, -28.0], [68.0, 6.0, -68.0], 13.0, 11.0, 18.0),
        b([20.0, -112.0, -4.0], [54.0, -76.0, -58.0], 19.0, 19.0, 20.0),
        b([0.0, -85.0, -50.0], [0.0, -45.0, -110.0], 42.0, 58.0, 30.0),
    ],
    ear: vec3(67.0, 10.0, -80.0),
    ear_size: vec2(60.0, 43.0),
    ear_out: 0.70,
    folds: 0.55,
    rims: 1.0,
};

/// A grown male Sumatran orangutan: hardly a brow, a high forehead, a big round
/// muzzle, and pads that frame the face.
pub const ORANGUTAN: Head = Head {
    scale: 0.8,
    swell: None,
    eye: vec3(31.0, 0.0, -11.0),
    ball: 10.6,
    open: [5.0, 4.7],
    corners: [vec2(18.0, -2.5), vec2(42.5, 0.5)],
    brow: [vec3(0.0, 20.0, -10.0), vec3(30.0, 19.0, -8.0), vec3(50.0, 12.0, -20.0)],
    brow_thick: [8.0, 7.0, 7.0],
    brow_soft: 14.0,
    bridge: [vec3(0.0, 2.0, -13.0), vec3(0.0, -26.0, 6.0)],
    bridge_thick: [8.0, 9.0],
    nose: [
        [vec3(0.0, -34.0, 9.0), vec3(12.0, 9.0, 10.0)],
        [vec3(10.0, -40.0, 16.0), vec3(9.5, 8.0, 11.0)],
        [vec3(3.0, -47.0, 20.0), vec3(10.0, 6.0, 10.0)],
    ],
    nose_soft: 8.0,
    shield: [vec2(0.0, -41.0), vec2(18.5, 12.5)],
    nostril: [vec3(7.0, -41.0, 27.0), vec3(6.8, 4.6, 12.0)],
    nostril_turn: [0.75, 0.2, 0.0],
    mouth: [vec3(0.0, -93.0, 48.0), vec3(47.0, -91.0, 22.0)],
    forms: &[
        f([0.0, 30.0, -72.0], [66.0, 72.0, 78.0], 1.0),
        f([34.0, 26.0, -48.0], [26.0, 40.0, 34.0], 20.0),
        f([0.0, 58.0, -42.0], [40.0, 40.0, 36.0], 24.0),
        f([26.0, -26.0, -20.0], [24.0, 24.0, 19.0], 10.0),
        f([46.0, -22.0, -28.0], [22.0, 24.0, 24.0], 16.0),
        f([0.0, -62.0, 0.0], [36.0, 36.0, 36.0], 18.0),
        f([10.0, -76.0, 16.0], [42.0, 30.0, 36.0], 16.0),
        f([0.0, -116.0, 8.0], [38.0, 28.0, 34.0], 16.0),
        f([54.0, -54.0, -52.0], [22.0, 46.0, 38.0], 22.0),
        f([82.0, -26.0, -36.0], [60.0, 98.0, 17.0], 26.0),
        f([112.0, -34.0, -28.0], [26.0, 76.0, 17.0], 18.0),
    ],
    bars: &[
        b([0.0, 34.0, -24.0], [42.0, 28.0, -34.0], 16.0, 14.0, 18.0),
        b([0.0, 62.0, -34.0], [78.0, 38.0, -38.0], 26.0, 22.0, 26.0),
        b([50.0, -16.0, -30.0], [70.0, 6.0, -68.0], 14.0, 12.0, 18.0),
        b([22.0, -114.0, -4.0], [58.0, -78.0, -58.0], 21.0, 21.0, 20.0),
        b([0.0, -90.0, -50.0], [0.0, -45.0, -110.0], 48.0, 62.0, 30.0),
    ],
    ear: vec3(58.0, -4.0, -92.0),
    ear_size: vec2(36.0, 25.0),
    ear_out: 0.3,
    folds: 0.35,
    rims: 1.0,
};

/// A white-handed gibbon: small, round, with a short flat face.
pub const GIBBON: Head = Head {
    scale: 0.36,
    swell: None,
    eye: vec3(17.0, 0.0, -8.0),
    ball: 8.4,
    open: [3.8, 3.5],
    corners: [vec2(10.2, -1.5), vec2(23.8, 0.3)],
    brow: [vec3(0.0, 10.0, -4.0), vec3(17.0, 12.5, -2.5), vec3(28.0, 7.0, -8.0)],
    brow_thick: [5.0, 4.6, 4.0],
    brow_soft: 5.0,
    bridge: [vec3(0.0, 0.0, -7.0), vec3(0.0, -12.0, 4.0)],
    bridge_thick: [4.2, 4.5],
    nose: [
        [vec3(0.0, -16.0, 5.0), vec3(5.5, 5.0, 5.0)],
        [vec3(4.5, -20.0, 7.5), vec3(4.5, 4.0, 6.0)],
        [vec3(1.5, -24.0, 8.0), vec3(5.0, 3.0, 5.5)],
    ],
    nose_soft: 4.0,
    shield: [vec2(0.0, -19.0), vec2(9.5, 7.0)],
    nostril: [vec3(3.8, -19.6, 13.2), vec3(1.2, 2.5, 5.0)],
    nostril_turn: [-0.75, 0.2, 0.0],
    mouth: [vec3(0.0, -34.0, 15.5), vec3(15.5, -32.5, 5.0)],
    forms: &[
        f([0.0, 12.0, -42.0], [33.0, 33.0, 44.0], 1.0),
        f([18.0, 10.0, -26.0], [14.0, 18.0, 20.0], 9.0),
        f([14.0, -12.0, -11.0], [11.0, 11.0, 9.5], 5.0),
        f([22.0, -9.0, -16.0], [10.0, 11.0, 13.0], 8.0),
        f([0.0, -24.0, -2.0], [14.5, 16.0, 15.5], 8.0),
        f([4.0, -29.0, 3.5], [14.0, 9.5, 13.0], 6.0),
        f([0.0, -41.0, 1.0], [12.5, 8.5, 12.5], 6.0),
        f([22.0, -22.0, -26.0], [9.0, 19.0, 18.0], 10.0),
    ],
    bars: &[
        b([0.0, 15.0, -12.0], [22.0, 13.0, -16.0], 7.5, 6.5, 8.0),
        b([25.0, -6.0, -17.0], [32.0, 3.0, -34.0], 6.0, 5.5, 9.0),
        b([9.0, -41.0, -2.0], [24.0, -30.0, -28.0], 8.0, 9.0, 9.0),
        b([0.0, -32.0, -26.0], [0.0, -18.0, -55.0], 18.0, 26.0, 14.0),
    ],
    ear: vec3(31.0, 6.0, -42.0),
    ear_size: vec2(24.0, 17.0),
    ear_out: 0.45,
    folds: 0.5,
    rims: 1.0,
};

/// A grown male mandrill: a long snout with ribbed swellings beside the nose.
pub const MANDRILL: Head = Head {
    scale: 0.62,
    swell: Some(([vec3(28.0, -20.0, 1.0), vec3(17.0, -62.0, 52.0)], 12.0)),
    eye: vec3(21.0, 0.0, -11.0),
    ball: 9.6,
    open: [4.6, 4.4],
    corners: [vec2(12.0, -2.5), vec2(30.0, 0.3)],
    brow: [vec3(0.0, 13.0, -5.0), vec3(22.0, 15.0, -3.0), vec3(40.0, 10.0, -11.0)],
    brow_thick: [4.8, 4.9, 4.4],
    brow_soft: 10.0,
    bridge: [vec3(0.0, 0.0, -9.0), vec3(0.0, -62.0, 66.0)],
    bridge_thick: [7.0, 9.0],
    nose: [
        [vec3(0.0, -71.0, 66.0), vec3(12.0, 10.0, 11.0)],
        [vec3(11.5, -80.0, 65.0), vec3(12.0, 13.0, 14.0)],
        [vec3(4.0, -90.0, 68.0), vec3(15.5, 8.0, 13.0)],
    ],
    nose_soft: 5.0,
    shield: [vec2(0.0, -75.0), vec2(24.0, 14.0)],
    nostril: [vec3(7.6, -79.0, 80.0), vec3(4.9, 4.5, 13.0)],
    nostril_turn: [0.6, 0.2, 0.0],
    mouth: [vec3(0.0, -103.0, 72.0), vec3(30.0, -102.0, 30.0)],
    forms: &[
        f([0.0, 20.0, -70.0], [48.0, 46.0, 66.0], 1.0),
        f([26.0, 22.0, -46.0], [26.0, 30.0, 34.0], 14.0),
        f([17.0, -20.0, -12.0], [17.0, 18.0, 15.0], 8.0),
        f([36.0, -16.0, -26.0], [17.0, 18.0, 22.0], 12.0),
        f([2.0, -93.0, 34.0], [30.0, 16.0, 38.0], 10.0),
        f([4.0, -115.0, 30.0], [25.0, 14.0, 37.0], 9.0),
        f([38.0, -46.0, -42.0], [16.0, 38.0, 34.0], 18.0),
    ],
    bars: &[
        b([0.0, 24.0, -14.0], [32.0, 20.0, -22.0], 10.0, 9.0, 11.0),
        b([0.0, -30.0, -14.0], [0.0, -80.0, 42.0], 27.0, 25.0, 14.0),
        b([27.0, -20.0, 0.0], [17.0, -62.0, 51.0], 12.0, 10.0, 5.0),
        b([14.0, -106.0, 10.0], [38.0, -70.0, -44.0], 14.0, 15.0, 14.0),
        b([0.0, -60.0, -40.0], [0.0, -30.0, -95.0], 32.0, 46.0, 24.0),
    ],
    ear: vec3(50.0, 10.0, -76.0),
    ear_size: vec2(32.0, 23.0),
    ear_out: 0.6,
    folds: 0.35,
    rims: 1.0,
};

/// A Japanese macaque: a bare red face in thick fur.
pub const MACAQUE: Head = Head {
    scale: 0.47,
    swell: None,
    eye: vec3(18.0, 0.0, -9.0),
    ball: 9.2,
    open: [3.7, 3.9],
    corners: [vec2(9.6, -2.2), vec2(26.4, 0.2)],
    brow: [vec3(0.0, 13.0, -5.0), vec3(18.0, 15.0, -3.0), vec3(33.0, 9.0, -11.0)],
    brow_thick: [5.5, 5.5, 5.0],
    brow_soft: 6.0,
    bridge: [vec3(0.0, 0.0, -7.0), vec3(0.0, -32.0, 17.0)],
    bridge_thick: [6.5, 7.0],
    nose: [
        [vec3(0.0, -36.0, 18.5), vec3(6.0, 5.5, 6.5)],
        [vec3(5.0, -38.5, 17.5), vec3(4.6, 4.2, 6.6)],
        [vec3(0.8, -43.0, 20.0), vec3(4.6, 3.6, 6.0)],
    ],
    nose_soft: 5.0,
    shield: [vec2(0.0, -39.0), vec2(12.0, 8.0)],
    nostril: [vec3(4.4, -39.6, 25.0), vec3(1.25, 3.4, 6.0)],
    nostril_turn: [-0.62, 0.2, 0.0],
    mouth: [vec3(0.0, -62.0, 25.0), vec3(22.0, -61.5, 10.0)],
    forms: &[
        f([0.0, 16.0, -52.0], [40.0, 40.0, 53.0], 1.0),
        f([22.0, 14.0, -34.0], [18.0, 24.0, 26.0], 11.0),
        f([15.0, -16.0, -11.0], [15.0, 15.0, 13.0], 7.0),
        f([29.0, -13.0, -20.0], [14.0, 15.0, 18.0], 10.0),
        f([5.0, -53.0, 6.0], [23.0, 14.0, 17.5], 8.0),
        // Between the corner of the mouth and the cheek.
        f([23.0, -56.0, -13.0], [13.0, 19.0, 18.0], 12.0),
        f([0.0, -73.0, 5.0], [20.0, 11.5, 17.0], 7.0),
        f([30.0, -36.0, -32.0], [12.0, 27.0, 25.0], 13.0),
    ],
    bars: &[
        b([0.0, 20.0, -13.0], [26.0, 17.0, -19.0], 8.5, 7.5, 9.0),
        b([0.0, -26.0, -6.0], [0.0, -50.0, 3.0], 19.5, 21.5, 10.0),
        b([11.0, -70.0, -2.0], [30.0, -52.0, -36.0], 11.0, 12.0, 11.0),
        b([0.0, -48.0, -32.0], [0.0, -26.0, -74.0], 25.0, 36.0, 19.0),
    ],
    ear: vec3(46.0, 13.0, -54.0),
    ear_size: vec2(36.0, 26.0),
    ear_out: 1.05,
    folds: 0.7,
    rims: 1.0,
};

/// A white-faced capuchin: big eyes, a short face, nostrils that look sideways.
pub const CAPUCHIN: Head = Head {
    scale: 0.33,
    swell: None,
    eye: vec3(14.0, -0.3, -8.6),
    ball: 8.0,
    open: [4.2, 4.8],
    corners: [vec2(7.0, -2.4), vec2(21.4, -0.4)],
    brow: [vec3(0.0, 11.0, 1.2), vec3(14.0, 12.5, 0.0), vec3(26.0, 8.5, -9.0)],
    brow_thick: [4.2, 3.8, 3.6],
    brow_soft: 7.0,
    bridge: [vec3(0.0, 3.0, -1.8), vec3(0.0, -16.5, 11.5)],
    bridge_thick: [3.6, 4.6],
    nose: [
        [vec3(0.0, -19.5, 11.6), vec3(8.0, 5.6, 7.2)],
        [vec3(9.3, -21.2, 8.4), vec3(3.4, 4.6, 6.0)],
        [vec3(0.0, -24.5, 12.2), vec3(5.0, 2.6, 4.5)],
    ],
    nose_soft: 2.8,
    shield: [vec2(0.0, -21.0), vec2(12.8, 7.0)],
    nostril: [vec3(8.3, -21.4, 14.0), vec3(2.0, 3.3, 5.0)],
    nostril_turn: [-0.75, 0.10, 0.95],
    mouth: [vec3(0.0, -32.0, 17.0), vec3(22.4, -37.0, 3.0)],
    forms: &[
        f([0.0, 10.0, -40.5], [38.0, 28.6, 44.0], 1.0),
        f([16.0, 14.0, -24.0], [16.0, 20.0, 21.0], 9.0),
        f([12.0, -11.5, -7.6], [11.5, 10.5, 9.5], 5.0),
        f([21.0, -8.0, -14.5], [10.5, 11.0, 13.0], 7.0),
        f([0.0, -27.5, 0.6], [20.0, 12.6, 16.5], 7.0),
        // The full upper lip, and the chin set back under it.
        f([10.0, -29.6, 6.0], [11.2, 5.6, 8.8], 5.0),
        f([0.0, -39.8, 4.0], [17.6, 8.2, 12.5], 5.0),
        f([22.0, -21.0, -26.0], [9.5, 18.0, 18.0], 9.0),
    ],
    bars: &[
        b([0.0, 15.0, -10.0], [21.0, 13.0, -15.0], 7.5, 6.5, 8.0),
        b([8.0, -39.0, -3.0], [22.0, -27.0, -28.0], 7.5, 8.5, 8.0),
        b([0.0, -28.0, -26.0], [0.0, -15.0, -56.0], 18.0, 27.0, 12.0),
    ],
    ear: vec3(36.0, 4.0, -51.0),
    ear_size: vec2(25.0, 19.0),
    ear_out: 0.75,
    folds: 0.26,
    rims: 0.25,
};
