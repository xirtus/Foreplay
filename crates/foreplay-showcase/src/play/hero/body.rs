//! Anatomical distance field of a human body in the bind (A) pose:
//! sculpted head and face, muscled torso and limbs, hands with articulated
//! fingers and a thumb, and bare feet. Everything is authored at the 1.82 m
//! reference and scaled uniformly; build and sex reshape the masses.

use super::rig::{self, arm_dir, palm_dir, Skeleton};
use super::sdf::*;
use bevy_math::{Mat3, Quat, Vec3};

/// Body shape knobs beyond the skeleton.
#[derive(Clone, Copy, Debug)]
pub struct Build {
    pub female: bool,
    /// -1 lean .. 0 average .. +1 heavy.
    pub mass: f32,
    /// 0 soft .. 1 athletic definition.
    pub muscle: f32,
    /// 0 young .. 1 old (softer jaw, sagging, thinner).
    pub age: f32,
    /// Face shape seed (small per-person variation of features).
    pub face_seed: u32,
}

impl Build {
    pub fn andreas() -> Self {
        Self { female: false, mass: 0.05, muscle: 0.75, age: 0.25, face_seed: 7 }
    }
}

/// Face feature variation derived from the seed.
#[derive(Clone, Copy, Debug)]
pub struct Face {
    pub nose_len: f32,
    pub nose_w: f32,
    pub jaw_w: f32,
    pub chin: f32,
    pub brow: f32,
    pub lip: f32,
    pub cheek: f32,
    pub eye_gap: f32,
}

impl Face {
    pub fn from_seed(seed: u32, female: bool) -> Self {
        let r = |k: u32| vnoise3(bevy_math::Vec3::new(seed as f32 * 1.37 + k as f32 * 7.1, 0.5, 0.5), 991) * 2.0 - 1.0;
        let f = if female { 1.0 } else { 0.0 };
        Self {
            nose_len: 1.0 + 0.10 * r(1) - 0.08 * f,
            nose_w: 1.0 + 0.12 * r(2) - 0.10 * f,
            jaw_w: 1.0 + 0.08 * r(3) - 0.10 * f,
            chin: 1.0 + 0.15 * r(4) - 0.12 * f,
            brow: 1.0 + 0.25 * r(5) - 0.45 * f,
            lip: 1.0 + 0.15 * r(6) + 0.15 * f,
            cheek: 1.0 + 0.2 * r(7),
            eye_gap: 1.0 + 0.04 * r(8),
        }
    }
}

/// Head-local frame: origin at the head centre of the 1.82 m reference.
pub const HEAD_C: Vec3 = Vec3::new(0.0, 1.705, 0.012);
/// Eye centres in head coordinates (left eye +x).
pub fn eye_center(side: f32, face: &Face) -> Vec3 {
    Vec3::new(side * 0.0325 * face.eye_gap, 0.009, 0.0675)
}
pub const EYE_R: f32 = 0.0119;

/// The body field at the 1.82 m reference scale (all inputs in reference metres).
#[derive(Debug)]
pub struct BodyField {
    /// Bind joints at reference scale.
    pub j: [Vec3; rig::NJ],
    pub b: Build,
    pub face: Face,
    /// Per-side cached hand frames (Y along fingers, Z back of hand).
    hand_rot: [Quat; 2],
}

impl BodyField {
    pub fn new(sk: &Skeleton, b: Build) -> Self {
        let s = sk.scale();
        let mut j = sk.bind;
        for p in &mut j {
            *p /= s;
        }
        let hand_rot = [1.0f32, -1.0].map(|side| {
            let y = arm_dir(side);
            let z = -palm_dir(side);
            let x = y.cross(z);
            Quat::from_mat3(&Mat3::from_cols(x, y, z))
        });
        Self { j, b, face: Face::from_seed(b.face_seed, b.female), hand_rot }
    }

    fn w(&self) -> f32 {
        1.0 + 0.11 * self.b.mass
    }

    // ------------------------------------------------------------ torso

    pub fn torso(&self, p: Vec3) -> f32 {
        let b = &self.b;
        let w = self.w();
        let fem = if b.female { 1.0 } else { 0.0 };
        let mus = b.muscle;
        let belly = (b.mass.max(0.0) * 0.045) + 0.006 * b.age;
        let hipw = 1.0 + 0.08 * fem + 0.05 * b.mass;
        let waist = (1.04 - 0.14 * fem) * w;
        let chestw = (1.08 - 0.14 * fem) * (1.0 + 0.04 * mus) * (1.0 + 0.06 * b.mass);
        let mut d = ellipsoid(p, Vec3::new(0.0, 0.955, -0.010), Vec3::new(0.158 * hipw, 0.118, 0.104 * (1.0 + 0.05 * b.mass)));
        d = smin(d, ellipsoid(p, Vec3::new(0.0, 1.105, 0.004 + belly * 0.4), Vec3::new(0.136 * waist, 0.155, 0.094 * w + belly)), 0.06);
        d = smin(d, ellipsoid(p, Vec3::new(0.0, 1.300, -0.014), Vec3::new(0.152 * chestw, 0.178, 0.108 * (1.0 + 0.04 * b.mass))), 0.06);
        d = smin(d, ellipsoid(p, Vec3::new(0.0, 1.405, -0.024), Vec3::new(0.150 * chestw, 0.085, 0.092)), 0.05);
        // pectorals / breasts
        for side in [1.0f32, -1.0] {
            if b.female {
                d = smin(d, ellipsoid(p, Vec3::new(side * 0.078, 1.285, 0.062), Vec3::new(0.068, 0.062, 0.058)), 0.035);
            } else {
                let c = Vec3::new(side * 0.072, 1.352, 0.046 + 0.006 * mus);
                let rot = Quat::from_rotation_z(side * 0.30);
                d = smin(d, ellipsoid_rot(p, c, Vec3::new(0.088, 0.050, 0.034 + 0.008 * mus), rot), 0.04);
            }
            // scapulae and lats
            d = smin(d, ellipsoid(p, Vec3::new(side * 0.082, 1.355, -0.082), Vec3::new(0.068, 0.090, 0.040)), 0.04);
            d = smin(d, ellipsoid_rot(p, Vec3::new(side * 0.118, 1.250, -0.030), Vec3::new(0.040, 0.110, 0.070), Quat::from_rotation_z(side * -0.25)), 0.05);
            // obliques over the iliac crest
            d = smin(d, ellipsoid(p, Vec3::new(side * 0.118, 1.015, 0.0), Vec3::new(0.045, 0.06, 0.075)), 0.05);
            // glutes
            d = smin(d, ellipsoid(p, Vec3::new(side * 0.070, 0.905, -0.058), Vec3::new(0.086 * hipw, 0.100, 0.072 + 0.012 * fem)), 0.04);
            // trapezius slope neck -> shoulder
            let sh = self.j[if side > 0.0 { rig::L_UARM } else { rig::R_UARM }];
            d = smin(d, round_cone(p, Vec3::new(side * 0.03, 1.488, -0.042), Vec3::new(sh.x * 0.80, 1.440, -0.032), 0.040, 0.030), 0.05);
            // deltoid cap
            let dc = sh + Vec3::new(side * 0.010, -0.018, 0.002);
            d = smin(d, ellipsoid_rot(p, dc, Vec3::new(0.046 + 0.006 * mus, 0.064, 0.052 + 0.004 * mus), Quat::from_rotation_z(side * -0.75)), 0.03);
        }
        // abdominal definition (subtle grooves)
        if mus > 0.4 && b.mass < 0.4 && !b.female {
            let g = (p.x.abs() - 0.0).max(0.0);
            let groove = (0.004 - g).max(0.0) * 0.4 * mus;
            d += groove * sstep(1.25, 1.05, p.y) * sstep(0.98, 1.05, p.y) * sstep(0.0, 0.05, p.z);
        }
        d
    }

    // ------------------------------------------------------------ neck

    pub fn neck(&self, p: Vec3) -> f32 {
        let fem = self.b.female;
        let r0 = if fem { 0.051 } else { 0.064 };
        let mut d = round_cone(p, Vec3::new(0.0, 1.465, -0.032), Vec3::new(0.0, 1.625, -0.012), r0, r0 * 0.86);
        // sternocleidomastoid ridges
        for side in [1.0f32, -1.0] {
            d = smin(d, capsule(p, Vec3::new(side * 0.050, 1.660, -0.020), Vec3::new(side * 0.018, 1.488, 0.030), 0.014), 0.02);
        }
        if !fem {
            d = smin(d, ellipsoid(p, Vec3::new(0.0, 1.555, 0.040), Vec3::new(0.011, 0.016, 0.012)), 0.012);
        }
        d
    }

    // ------------------------------------------------------------ head

    /// Head field in reference metres (input `p` in body reference space).
    pub fn head(&self, p: Vec3) -> f32 {
        let q = p - HEAD_C;
        let f = &self.face;
        let fem = if self.b.female { 1.0 } else { 0.0 };
        let age = self.b.age;
        // cranium + face mass
        let mut d = ellipsoid(q, Vec3::new(0.0, 0.026, -0.014), Vec3::new(0.0765, 0.088, 0.100));
        d = smin(d, ellipsoid(q, Vec3::new(0.0, -0.004, 0.026), Vec3::new(0.069, 0.082, 0.074)), 0.03);
        // forehead slope
        d = smin(d, ellipsoid(q, Vec3::new(0.0, 0.042, 0.030), Vec3::new(0.064, 0.052, 0.052)), 0.03);
        // jaw: gonion -> chin bars + fill
        let jw = 0.056 * f.jaw_w * (1.0 - 0.03 * age);
        let chin = Vec3::new(0.0, -0.103 - 0.006 * f.chin, 0.068 + 0.010 * f.chin);
        for side in [1.0f32, -1.0] {
            let gon = Vec3::new(side * jw, -0.066 - 0.004 * age, -0.020);
            d = smin(d, round_cone(q, gon, chin + Vec3::new(side * 0.016, 0.006, -0.004), 0.017, 0.016), 0.03);
            // cheekbones
            let cb = Vec3::new(side * 0.053, -0.006, 0.050);
            d = smin(d, ellipsoid(q, cb, Vec3::new(0.022, 0.013, 0.024) * f.cheek.max(0.6)), 0.022);
            // soft cheeks
            d = smin(d, ellipsoid(q, Vec3::new(side * 0.040, -0.040 - 0.006 * age, 0.058), Vec3::new(0.026, 0.030, 0.026)), 0.025);
        }
        d = smin(d, ellipsoid(q, Vec3::new(0.0, -0.058, 0.030), Vec3::new(0.054 * f.jaw_w, 0.050, 0.060)), 0.03);
        d = smin(d, ellipsoid(q, chin, Vec3::new(0.021 + 0.004 * (1.0 - fem), 0.018, 0.017)), 0.018);
        // brow ridge
        let bh = 0.030;
        for side in [1.0f32, -1.0] {
            d = smin(
                d,
                round_cone(q, Vec3::new(0.0, bh, 0.088), Vec3::new(side * 0.050, bh + 0.002, 0.071), 0.010 + 0.003 * f.brow, 0.008),
                0.018,
            );
        }
        // eye sockets
        for side in [1.0f32, -1.0] {
            let e = eye_center(side, f);
            d = ssub(d, ellipsoid(q, e + Vec3::new(0.0, 0.002, 0.016), Vec3::new(0.021, 0.0145, 0.018)), 0.012);
        }
        // eyelids: skin over the eyeball with an almond opening
        for side in [1.0f32, -1.0] {
            let e = eye_center(side, f);
            let l = q - e;
            let lid_sphere = l.length() - (EYE_R + 0.0016);
            let xs = l.x * side; // + towards the temple
            let open_h = 0.0049 * (1.0 - (xs / 0.0150).powi(2)).max(0.0) + 0.0006;
            let tilt = 0.0015 * (xs / 0.015);
            let opening = (l.y - tilt + 0.0010).abs() - open_h;
            let front = -l.z; // only cut in front of the eye centre
            let lid = smax(lid_sphere, -smax(opening, front - 0.002, 0.002), 0.0015);
            d = smin(d, lid, 0.005);
            // under-eye / upper lid crease
            d = smin(d, capsule(q, e + Vec3::new(-side * 0.012, 0.0115, 0.006), e + Vec3::new(side * 0.012, 0.0125, 0.004), 0.0025), 0.004);
        }
        // nose
        let nl = f.nose_len;
        let nw = f.nose_w;
        let bridge = Vec3::new(0.0, 0.010, 0.090);
        let tip = Vec3::new(0.0, -0.029 * nl, 0.110 + 0.004 * nl);
        d = smin(d, round_cone(q, bridge, tip - Vec3::new(0.0, 0.0, 0.004), 0.0068, 0.0095 * nw), 0.010);
        d = smin(d, sphere(q, tip, 0.0090 * nw), 0.006);
        for side in [1.0f32, -1.0] {
            d = smin(d, ellipsoid(q, Vec3::new(side * 0.0132 * nw, -0.035 * nl, 0.0965), Vec3::new(0.0072, 0.0064, 0.0082) * nw), 0.006);
            // nostrils
            d = ssub(d, ellipsoid_rot(q, Vec3::new(side * 0.0074 * nw, -0.0405 * nl, 0.1010), Vec3::new(0.0034, 0.0021, 0.0050), Quat::from_rotation_y(side * 0.4)), 0.002);
            // nasolabial fold
            // (only with age: on young faces a thin groove reads as a scar)
            let fold = (age - 0.45).max(0.0);
            if fold > 0.0 {
                d = ssub(d, capsule(q, Vec3::new(side * 0.024, -0.036, 0.094), Vec3::new(side * 0.030, -0.060, 0.086), 0.0008 + 0.0016 * fold), 0.006);
            }
        }
        // mouth
        let lip = f.lip;
        let up = Vec3::new(0.0, -0.0560, 0.0935);
        let lo = Vec3::new(0.0, -0.0672, 0.0905);
        d = smin(d, ellipsoid(q, up, Vec3::new(0.0245, 0.0056 * lip, 0.0098)), 0.007);
        d = smin(d, ellipsoid(q, lo, Vec3::new(0.0215, 0.0066 * lip, 0.0094)), 0.007);
        // cupid's bow / philtrum
        d = ssub(d, capsule(q, Vec3::new(0.0, -0.046, 0.104), Vec3::new(0.0, -0.053, 0.1045), 0.0018), 0.003);
        // mouth line (slightly smiling corners)
        let ml = {
            let x = q.x;
            let yl = -0.0620 + 0.0015 * (x / 0.024).powi(2);
            // the groove tapers shut at the corners instead of ending in a pit
            let taper = (1.0 - (x / 0.0245).powi(2)).max(0.0).sqrt();
            let slab = (q.y - yl).abs() - 0.0007 * taper;
            let ext = x.abs() - 0.0235;
            let dep = 0.083 - q.z;
            slab.max(ext).max(dep)
        };
        d = ssub(d, ml, 0.0016);
        // mentolabial sulcus
        d = ssub(d, capsule(q, Vec3::new(-0.012, -0.080, 0.090), Vec3::new(0.012, -0.080, 0.090), 0.0022), 0.006);
        // ears
        for side in [1.0f32, -1.0] {
            let ec = Vec3::new(side * 0.0745, 0.000, -0.012);
            let rot = Quat::from_rotation_x(-0.22) * Quat::from_rotation_y(side * 0.32);
            let mut ear = ellipsoid_rot(q, ec + Vec3::new(side * 0.006, 0.0, 0.0), Vec3::new(0.0085, 0.031, 0.019), rot);
            ear = smin(ear, ellipsoid_rot(q, ec + Vec3::new(side * 0.004, -0.024, 0.002), Vec3::new(0.007, 0.011, 0.010), rot), 0.004);
            // concha bowl and helix fold
            ear = ssub(ear, ellipsoid_rot(q, ec + Vec3::new(side * 0.0145, -0.002, 0.004), Vec3::new(0.0065, 0.014, 0.010), rot), 0.003);
            ear = ssub(ear, ellipsoid_rot(q, ec + Vec3::new(side * 0.0135, 0.012, -0.002), Vec3::new(0.004, 0.011, 0.012), rot), 0.002);
            d = smin(d, ear, 0.006);
        }
        d
    }

    // ------------------------------------------------------------ arms

    pub fn arm(&self, p: Vec3, side: f32) -> f32 {
        let (ua, fa, ha) = if side > 0.0 { (rig::L_UARM, rig::L_FARM, rig::L_HAND) } else { (rig::R_UARM, rig::R_FARM, rig::R_HAND) };
        let (sh, el, wr) = (self.j[ua], self.j[fa], self.j[ha]);
        let a = arm_dir(side);
        let w = self.w();
        let fem = if self.b.female { 0.82 } else { 1.08 };
        let mus = self.b.muscle;
        let rot = Quat::from_rotation_arc(Vec3::Y, a);
        let mut d = round_cone(p, sh + a * 0.02, el, 0.050 * w * fem, 0.037 * fem);
        // biceps (front, +Z) and triceps (back)
        d = smin(d, ellipsoid_rot(p, sh + a * 0.165 + Vec3::Z * 0.012, Vec3::new(0.034 + 0.006 * mus, 0.085, 0.034 + 0.008 * mus) * fem * w, rot), 0.025);
        d = smin(d, ellipsoid_rot(p, sh + a * 0.125 - Vec3::Z * 0.014, Vec3::new(0.036, 0.100, 0.034 + 0.004 * mus) * fem * w, rot), 0.025);
        // elbow
        d = smin(d, sphere(p, el - Vec3::Z * 0.010, 0.031 * fem), 0.02);
        // forearm: flatter towards the wrist
        let fr = Quat::from_mat3(&Mat3::from_cols(a.cross(Vec3::Z).normalize(), a, Vec3::Z));
        d = smin(d, round_cone(p, el, wr - a * 0.01, 0.038 * fem * w, 0.024 * fem), 0.02);
        d = smin(d, ellipsoid_rot(p, el + a * 0.070 + Vec3::Z * 0.004, Vec3::new(0.034, 0.090, 0.041) * fem * (1.0 + 0.06 * mus) * w, fr), 0.03);
        d = smin(d, ellipsoid_rot(p, wr - a * 0.018, Vec3::new(0.017, 0.030, 0.026) * fem, fr), 0.015);
        d
    }

    // ------------------------------------------------------------ hands

    pub fn hand(&self, p: Vec3, side: f32) -> f32 {
        let hi = if side > 0.0 { 0 } else { 1 };
        let ha = if side > 0.0 { rig::L_HAND } else { rig::R_HAND };
        let wr = self.j[ha];
        let rot = self.hand_rot[hi];
        let sc = if self.b.female { 0.90 } else { 1.0 } * (1.0 + 0.04 * self.b.mass);
        // hand-local: y along fingers, z back of hand, x = y × z
        let l = rot.inverse() * (p - wr) / sc;
        // thumb side is +Z in character space -> local
        let t_loc = rot.inverse() * Vec3::Z;
        let tx = t_loc.x.signum(); // which local x is the thumb side
        let mut d = round_box(l, Vec3::new(0.0, 0.050, -0.001), Vec3::new(0.041, 0.047, 0.0135), Quat::IDENTITY, 0.0125);
        // wrist blend
        d = smin(d, ellipsoid(l, Vec3::new(0.0, 0.004, 0.0), Vec3::new(0.026, 0.02, 0.017)), 0.012);
        // thenar / hypothenar pads (palm side = -z)
        d = smin(d, ellipsoid(l, Vec3::new(tx * 0.022, 0.028, -0.010), Vec3::new(0.020, 0.030, 0.014)), 0.010);
        d = smin(d, ellipsoid(l, Vec3::new(-tx * 0.026, 0.040, -0.008), Vec3::new(0.014, 0.034, 0.011)), 0.010);
        // knuckles on the back
        for (k, &(xo, base, l1, l2, l3, r)) in FINGERS.iter().enumerate() {
            let x = tx * xo;
            let spread = tx * [0.07f32, 0.0, -0.06, -0.14][k];
            let dir = Vec3::new(spread.sin(), spread.cos(), 0.0);
            let k0 = Vec3::new(x, base, 0.0);
            // a gentle natural curl towards the palm (-z)
            let bend = |v: Vec3, ang: f32| (Quat::from_axis_angle(dir.cross(Vec3::Z).normalize(), -ang) * v).normalize();
            let d1 = bend(dir, 0.10);
            let k1 = k0 + d1 * l1;
            let d2 = bend(dir, 0.26);
            let k2 = k1 + d2 * l2;
            let d3 = bend(dir, 0.38);
            let k3 = k2 + d3 * l3;
            let mut fd = round_cone(l, k0 - dir * 0.006, k1, r * 1.05, r * 0.92);
            fd = smin(fd, round_cone(l, k1, k2, r * 0.92, r * 0.84), 0.003);
            fd = smin(fd, round_cone(l, k2, k3 - d3 * (r * 0.55), r * 0.84, r * 0.74), 0.003);
            // knuckle bump
            fd = smin(fd, sphere(l, k0 + Vec3::Z * 0.004, r * 1.05), 0.004);
            d = smin(d, fd, 0.006);
        }
        // thumb
        let tb = Vec3::new(tx * 0.028, 0.020, -0.006);
        let td = Vec3::new(tx * 0.62, 0.72, -0.32).normalize();
        let t1 = tb + td * 0.040;
        let td2 = (td + Vec3::new(-tx * 0.15, 0.25, -0.12)).normalize();
        let t2 = t1 + td2 * 0.031;
        let td3 = (td2 + Vec3::new(-tx * 0.10, 0.15, -0.15)).normalize();
        let t3 = t2 + td3 * 0.026;
        let mut th = round_cone(l, tb, t1, 0.0155, 0.0115);
        th = smin(th, round_cone(l, t1, t2, 0.0112, 0.0100), 0.004);
        th = smin(th, round_cone(l, t2, t3 - td3 * 0.005, 0.0100, 0.0085), 0.003);
        d = smin(d, th, 0.012);
        d * sc
    }

    /// Hand-local frame for painting/weights: returns (local point, thumb x sign).
    pub fn hand_local(&self, p: Vec3, side: f32) -> (Vec3, f32) {
        let hi = if side > 0.0 { 0 } else { 1 };
        let ha = if side > 0.0 { rig::L_HAND } else { rig::R_HAND };
        let rot = self.hand_rot[hi];
        let sc = if self.b.female { 0.90 } else { 1.0 } * (1.0 + 0.04 * self.b.mass);
        let l = rot.inverse() * (p - self.j[ha]) / sc;
        let t_loc = rot.inverse() * Vec3::Z;
        (l, t_loc.x.signum())
    }

    // ------------------------------------------------------------ legs

    pub fn leg(&self, p: Vec3, side: f32) -> f32 {
        let (th, sh, ft) = if side > 0.0 { (rig::L_THIGH, rig::L_SHIN, rig::L_FOOT) } else { (rig::R_THIGH, rig::R_SHIN, rig::R_FOOT) };
        let (hip, kn, an) = (self.j[th], self.j[sh], self.j[ft]);
        let w = self.w();
        let fem = if self.b.female { 1.0 } else { 0.0 };
        let mus = self.b.muscle;
        let thr = Quat::from_rotation_arc(Vec3::Y, (kn - hip).normalize());
        let mut d = round_cone(p, hip + Vec3::new(side * 0.004, 0.03, -0.01), kn, (0.090 + 0.008 * fem) * w, 0.052);
        // quadriceps, inner adductors, hamstrings
        d = smin(d, ellipsoid_rot(p, hip.lerp(kn, 0.48) + Vec3::new(side * 0.012, 0.0, 0.026), Vec3::new(0.062, 0.20, 0.056 + 0.006 * mus) * w, thr), 0.04);
        d = smin(d, ellipsoid_rot(p, hip.lerp(kn, 0.25) + Vec3::new(-side * 0.035, 0.0, 0.0), Vec3::new(0.055, 0.13, 0.060) * w, thr), 0.04);
        d = smin(d, ellipsoid_rot(p, hip.lerp(kn, 0.45) + Vec3::new(0.0, 0.0, -0.030), Vec3::new(0.058, 0.18, 0.050) * w, thr), 0.04);
        // knee + patella
        d = smin(d, sphere(p, kn + Vec3::Z * 0.006, 0.050), 0.03);
        d = smin(d, ellipsoid(p, kn + Vec3::new(0.0, 0.012, 0.040), Vec3::new(0.026, 0.030, 0.014)), 0.015);
        // shin + calf
        let shr = Quat::from_rotation_arc(Vec3::Y, (an - kn).normalize());
        d = smin(d, round_cone(p, kn, an, 0.046, 0.028), 0.03);
        d = smin(d, ellipsoid_rot(p, kn.lerp(an, 0.28) + Vec3::new(-side * 0.004, 0.0, -0.030), Vec3::new(0.050 - 0.004 * fem, 0.115, 0.046 + 0.004 * mus) * w, shr), 0.03);
        // ankle bones
        d = smin(d, sphere(p, an + Vec3::new(side * 0.022, 0.006, 0.0), 0.016), 0.012);
        d = smin(d, sphere(p, an + Vec3::new(-side * 0.018, 0.012, 0.004), 0.015), 0.012);
        d
    }

    /// Bare foot with toes (sandals / beach NPCs).
    pub fn foot(&self, p: Vec3, side: f32) -> f32 {
        let (ft, tb) = if side > 0.0 { (rig::L_FOOT, rig::L_TOE) } else { (rig::R_FOOT, rig::R_TOE) };
        let (an, ball) = (self.j[ft], self.j[tb]);
        let fwd = Vec3::new(ball.x - an.x, 0.0, ball.z - an.z).normalize();
        let lat = Vec3::Y.cross(fwd).normalize(); // +X-ish for a forward foot... left of foot
        let heel = Vec3::new(an.x, 0.035, an.z - 0.040);
        let mut d = round_cone(p, heel, an + Vec3::new(0.0, -0.01, 0.0), 0.034, 0.030);
        d = smin(d, round_cone(p, heel + fwd * 0.03, ball + Vec3::new(0.0, 0.0, 0.0), 0.030, 0.026), 0.03);
        // flatten the sole
        d = smax(d, 0.002 - p.y, 0.012);
        for (o, l, r) in [(0.026f32, 0.052f32, 0.0125f32), (0.008, 0.050, 0.0095), (-0.008, 0.045, 0.0088), (-0.022, 0.040, 0.0082), (-0.034, 0.034, 0.0078)].iter() {
            let base = ball + lat * (-o * side) + Vec3::new(0.0, -0.002, 0.0);
            let tip = base + fwd * *l * 0.75 + Vec3::new(0.0, -0.010, 0.0);
            d = smin(d, round_cone(p, base, tip, *r, r * 0.85), 0.008);
        }
        d
    }

    /// Whole naked body (no head detail cut-offs) in reference metres.
    pub fn body(&self, p: Vec3) -> f32 {
        let mut d = self.torso(p);
        d = smin(d, self.neck(p), 0.035);
        // head only near the head (expensive)
        if (p - HEAD_C).length() < 0.20 {
            d = smin(d, self.head(p), 0.02);
        } else {
            d = d.min((p - HEAD_C).length() - 0.10);
        }
        for side in [1.0f32, -1.0] {
            d = smin(d, self.arm(p, side), 0.04);
            d = smin(d, self.leg(p, side), 0.05);
            let ha = if side > 0.0 { rig::L_HAND } else { rig::R_HAND };
            let hc = self.j[ha] + arm_dir(side) * 0.07;
            if (p - hc).length() < 0.16 {
                d = smin(d, self.hand(p, side), 0.012);
            } else {
                d = d.min((p - hc).length() - 0.11);
            }
            d = smin(d, self.foot(p, side), 0.03);
        }
        d
    }

    /// Smoothed body used under garments: no fingers, softer features.
    pub fn body_under_cloth(&self, p: Vec3) -> f32 {
        let mut d = self.torso(p);
        d = smin(d, self.neck(p), 0.05);
        for side in [1.0f32, -1.0] {
            d = smin(d, self.arm(p, side), 0.05);
            d = smin(d, self.leg(p, side), 0.07);
        }
        d
    }
}

/// (lateral offset from the palm centre towards the thumb, knuckle distance
/// along the hand, phalanx lengths, base radius) for index..pinky.
const FINGERS: [(f32, f32, f32, f32, f32, f32); 4] = [
    (0.027, 0.090, 0.044, 0.026, 0.022, 0.0090),
    (0.008, 0.095, 0.048, 0.030, 0.023, 0.0093),
    (-0.011, 0.092, 0.045, 0.028, 0.022, 0.0087),
    (-0.028, 0.083, 0.036, 0.021, 0.019, 0.0076),
];

/// Joint segments (per finger) used for skin weights of the fingers.
pub fn finger_segments(bf: &BodyField, side: f32) -> Vec<(usize, Vec3, Vec3)> {
    let (ha, f1, f2, th) = if side > 0.0 { (rig::L_HAND, rig::L_FING1, rig::L_FING2, rig::L_THUMB) } else { (rig::R_HAND, rig::R_FING1, rig::R_FING2, rig::R_THUMB) };
    let hi = if side > 0.0 { 0 } else { 1 };
    let rot = bf.hand_rot[hi];
    let wr = bf.j[ha];
    let sc = if bf.b.female { 0.90 } else { 1.0 } * (1.0 + 0.04 * bf.b.mass);
    let t_loc = rot.inverse() * Vec3::Z;
    let tx = t_loc.x.signum();
    let to_w = |l: Vec3| wr + rot * (l * sc);
    let mut out = Vec::new();
    for (k, &(xo, base, l1, l2, l3, _r)) in FINGERS.iter().enumerate() {
        let spread = tx * [0.07f32, 0.0, -0.06, -0.14][k];
        let dir = Vec3::new(spread.sin(), spread.cos(), 0.0);
        let k0 = Vec3::new(tx * xo, base, 0.0);
        let k1 = k0 + dir * l1;
        let k3 = k1 + dir * (l2 + l3);
        out.push((f1, to_w(k0), to_w(k1)));
        out.push((f2, to_w(k1), to_w(k3)));
        out.push((ha, to_w(Vec3::new(tx * xo, 0.01, 0.0)), to_w(k0 - dir * 0.012)));
    }
    let tb = Vec3::new(tx * 0.028, 0.020, -0.006);
    let td = Vec3::new(tx * 0.62, 0.72, -0.32).normalize();
    out.push((th, to_w(tb + td * 0.012), to_w(tb + td * 0.10)));
    out
}
