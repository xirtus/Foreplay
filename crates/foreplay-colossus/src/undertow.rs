// SPDX-License-Identifier: MPL-2.0
//! Undertow: an animal of the deep sea, two hundred metres from snout to tail, that hauls itself
//! ashore on its arms. Broad gulper's jaw with needle teeth, gills that glow before it breathes,
//! loose wet hide over real muscles, a long eel's tail with a fin along it. Our own design.
//!
//! Proportions follow living animals that carry their weight on their arms: the shoulders of a
//! sea lion, the flat skull and underbite of an anglerfish, the skin folds of an elephant.

use crate::flesh::{Hide, Lump, cells, cells_nearest, noise};
use crate::mesh::{Part, Skinned};
use crate::skeleton::Skeleton;
use bevy_math::Vec3;

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Numbers of the joints that other code moves.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joints {
    pub hips: usize,
    /// From the hips to the chest.
    pub spine: [usize; 3],
    pub neck: [usize; 2],
    pub head: usize,
    pub jaw: usize,
    pub tail: Vec<usize>,
    /// Right (-Z is its left when it faces +X, so side 0 is -Z) and left.
    pub arm: [Arm; 2],
    pub leg: [Leg; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arm {
    pub blade: usize,
    pub upper: usize,
    pub fore: usize,
    pub hand: usize,
    pub fingers: [[usize; 2]; 5],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Leg {
    pub thigh: usize,
    pub shin: usize,
    pub foot: usize,
    pub toes: [usize; 4],
}

/// The whole animal at rest.
#[derive(Clone, Debug, Default)]
pub struct Undertow {
    pub skeleton: Skeleton,
    pub joints: Joints,
    /// Skin first, then claws and teeth, eyes, mouth, glowing gills.
    pub parts: Vec<Skinned>,
}

/// Skin, horn, eyes, mouth, gills, fins.
pub const PARTS: usize = 6;

const CHEST: Vec3 = Vec3::new(46.0, 36.0, 0.0);
const HEAD: Vec3 = Vec3::new(80.0, 45.0, 0.0);

/// Tail joints: the way it lies at rest.
fn tail_at(k: usize) -> Vec3 {
    let t = k as f32 / 9.0;
    v(-10.0 - 105.0 * t, 27.0 - 23.0 * (t * 1.35).min(1.0).powf(0.8), 0.0)
}

fn tail_thick(t: f32) -> f32 {
    8.6 * (1.0 - t).powf(0.85) + 0.7
}

impl Undertow {
    /// Its skeleton alone.
    #[must_use]
    pub fn bones() -> (Skeleton, Joints) {
        bones()
    }

    /// The middle of the open mouth in a pose, and the way it points.
    #[must_use]
    pub fn mouth(&self, moves: &[bevy_math::Affine3A]) -> (Vec3, Vec3) {
        let m = &moves[self.joints.head];
        (m.transform_point3(HEAD + v(17.0, -4.2, 0.0)), m.transform_vector3(Vec3::X))
    }

    /// Sculpts it. `cell` is the fineness of the hide in metres: 0.35 shows folds and scutes,
    /// 0.8 is quick.
    #[must_use]
    pub fn grow(cell: f32) -> Self {
        let (skeleton, joints) = bones();
        let parts = (0..PARTS).map(|k| Self::grow_part(&joints, k, cell)).collect();
        Self { skeleton, joints, parts }
    }

    /// Sculpts part `k` of [`PARTS`] alone, for programs that show how far they are.
    #[must_use]
    pub fn grow_part(joints: &Joints, k: usize, cell: f32) -> Skinned {
        let hide = match k {
            0 => Hide::Skin,
            1 => Hide::Horn,
            2 => Hide::Eye,
            3 => Hide::Mouth,
            4 => Hide::Glow,
            _ => Hide::Fin,
        };
        if !cell.is_finite() || cell <= 0.0 {
            return Skinned { hide, ..Skinned::default() };
        }
        let (lumps, fine) = match k {
            0 => (flesh(joints), 1.0),
            1 => (horn(joints), 0.55),
            2 => (eyes(joints), 0.4),
            3 => (mouth(joints), 0.8),
            4 => (gills(joints), 0.6),
            // webs are thin: coarser than this they tear
            _ => (fins(joints), (0.25 / cell).min(0.75)),
        };
        let relief = (k == 0).then(|| Box::new(relief) as crate::mesh::Relief);
        let part = Part { hide, lumps, cell: cell * fine, relief };
        if k == 0 {
            Skinned::grow_bounded(&part, -0.88, 1.20, Some(&relief_can_flip))
        } else {
            Skinned::grow(&part)
        }
    }
}

const SIDES: [f32; 2] = [-1.0, 1.0];
const SHOULDER: Vec3 = Vec3::new(50.0, 36.0, 12.5);
const ELBOW: Vec3 = Vec3::new(41.0, 21.0, 23.0);
const WRIST: Vec3 = Vec3::new(53.0, 5.4, 24.5);
const HIP: Vec3 = Vec3::new(1.0, 25.0, 8.5);
const KNEE: Vec3 = Vec3::new(12.0, 14.5, 16.0);
const ANKLE: Vec3 = Vec3::new(1.0, 5.0, 16.5);

fn mirror(p: Vec3, s: f32) -> Vec3 {
    v(p.x, p.y, p.z * s)
}

/// Finger `k`: its root, middle and tip on the ground.
fn finger(k: usize) -> [Vec3; 3] {
    let a = [-1.05f32, -0.52, -0.08, 0.36, 0.85][k];
    let l = [9.5f32, 13.5, 15.0, 13.8, 10.5][k];
    let way = v(a.cos(), 0.0, a.sin());
    let root = WRIST + way * 3.4 + v(0.0, -1.3, 0.0);
    [root, root + way * l * 0.45 + v(0.0, 0.9, 0.0), v(root.x, 1.15, root.z) + way * l]
}

fn toe(k: usize) -> [Vec3; 2] {
    let a = [-0.7f32, -0.22, 0.24, 0.75][k];
    let way = v(a.cos(), 0.0, a.sin());
    let root = ANKLE + way * 2.0 + v(0.0, -1.4, 0.0);
    [root, v(root.x, 1.0, root.z) + way * 8.5]
}

fn bones() -> (Skeleton, Joints) {
    let mut s = Skeleton::default();
    let mut j = Joints { hips: s.add("hips", None, v(0.0, 28.0, 0.0)), ..Joints::default() };
    let mut last = j.hips;
    for (k, x) in [(0, v(14.0, 31.0, 0.0)), (1, v(29.0, 34.5, 0.0)), (2, CHEST)] {
        last = s.add(&format!("spine{k}"), Some(last), x);
        j.spine[k] = last;
    }
    let chest = last;
    for (k, x) in [(0, v(60.0, 40.0, 0.0)), (1, v(70.0, 43.0, 0.0))] {
        last = s.add(&format!("neck{k}"), Some(last), x);
        j.neck[k] = last;
    }
    j.head = s.add("head", Some(last), HEAD);
    j.jaw = s.add("jaw", Some(j.head), HEAD + v(-1.0, -4.5, 0.0));
    let mut last = j.hips;
    for k in 0..9 {
        last = s.add(&format!("tail{k}"), Some(last), tail_at(k));
        j.tail.push(last);
    }
    for (n, side) in SIDES.into_iter().enumerate() {
        let m = |p| mirror(p, side);
        let a = &mut j.arm[n];
        a.blade = s.add(&format!("blade{n}"), Some(chest), m(v(44.0, 42.0, 5.0)));
        a.upper = s.add(&format!("upper{n}"), Some(a.blade), m(SHOULDER));
        a.fore = s.add(&format!("fore{n}"), Some(a.upper), m(ELBOW));
        a.hand = s.add(&format!("hand{n}"), Some(a.fore), m(WRIST));
        for k in 0..5 {
            let f = finger(k);
            let root = s.add(&format!("finger{n}{k}"), Some(a.hand), m(f[0]));
            a.fingers[k] = [root, s.add(&format!("fingertip{n}{k}"), Some(root), m(f[1]))];
        }
        let l = &mut j.leg[n];
        l.thigh = s.add(&format!("thigh{n}"), Some(j.hips), m(HIP));
        l.shin = s.add(&format!("shin{n}"), Some(l.thigh), m(KNEE));
        l.foot = s.add(&format!("foot{n}"), Some(l.shin), m(ANKLE));
        for k in 0..4 {
            l.toes[k] = s.add(&format!("toe{n}{k}"), Some(l.foot), m(toe(k)[0]));
        }
    }
    (s, j)
}

fn flesh(j: &Joints) -> Vec<Lump> {
    let mut o = Vec::with_capacity(260);
    let l = Lump::new;
    let [s0, s1, s2] = j.spine;
    // trunk: hips, belly hanging between the limbs, deep chest
    o.push(l(j.hips, v(-6.0, 26.5, 0.0), v(8.0, 27.5, 0.0), 8.8, 9.6).melt(5.0));
    o.push(l(s0, v(8.0, 26.5, 0.0), v(22.0, 28.0, 0.0), 9.8, 11.2).melt(6.0));
    o.push(l(s1, v(20.0, 26.0, 0.0), v(36.0, 28.5, 0.0), 11.0, 13.0).melt(6.0));
    o.push(l(s2, v(36.0, 29.0, 0.0), v(50.0, 32.0, 0.0), 13.4, 12.2).melt(6.0));
    // the ridge of the back: long muscles either side of the spine
    let back = [(j.hips, v(-8.0, 34.0, 0.0)), (s0, v(8.0, 36.6, 0.0)), (s1, v(24.0, 39.6, 0.0)), (s2, v(40.0, 44.0, 0.0)), (j.neck[0], v(56.0, 48.6, 0.0)), (j.neck[1], v(68.0, 50.0, 0.0))];
    for w in back.windows(2) {
        for s in SIDES {
            let off = v(0.0, 0.0, 2.6 * s);
            o.push(l(w[0].0, w[0].1 + off, w[1].1 + off, 2.7, 2.7).melt(2.2));
        }
        // knuckles of the backbone show through the skin
        for t in [0.0, 0.33, 0.66] {
            o.push(Lump::new(w[0].0, w[0].1.lerp(w[1].1, t) + v(-0.7, 1.2, 0.0), w[0].1.lerp(w[1].1, t) + v(0.9, 1.7, 0.0), 1.0, 0.9).melt(1.6));
        }
    }
    // neck and throat: thick, with a bag of skin under the jaw
    o.push(l(j.neck[0], v(50.0, 34.0, 0.0), v(66.0, 40.0, 0.0), 11.2, 9.4).melt(5.0));
    o.push(l(j.neck[1], v(64.0, 40.0, 0.0), v(78.0, 43.5, 0.0), 9.4, 8.4).melt(4.0));
    o.push(l(j.neck[1], v(58.0, 31.0, 0.0), v(78.0, 35.0, 0.0), 6.6, 5.4).belly(1.6).melt(5.0));
    // head: a flat broad skull, brows, cheeks, snout
    let h = |x: f32, y: f32, z: f32| HEAD + v(x, y, z);
    o.push(l(j.head, h(-2.0, 0.6, 0.0), h(12.0, 0.4, 0.0), 10.4, 8.2).flat(Vec3::Y * 0.60).melt(2.6));
    o.push(l(j.head, h(10.0, -0.2, 0.0), h(20.0, -1.5, 0.0), 8.2, 5.8).flat(Vec3::Y * 0.52).melt(2.4));
    for s in SIDES {
        let m = |x: f32, y: f32, z: f32| h(x, y, z * s);
        // brow over the eye, cheekbone, the muscle that shuts the jaw
        o.push(l(j.head, m(3.0, 5.2, 5.6), m(13.5, 3.3, 4.8), 1.7, 1.1).belly(0.5).melt(1.6));
        o.push(l(j.head, m(-1.0, -0.6, 8.0), m(13.0, -1.2, 6.6), 1.9, 1.2).belly(0.6).melt(1.8));
        o.push(l(j.head, m(-4.0, 3.6, 6.4), m(0.5, -6.0, 7.6), 3.6, 2.4).belly(1.2).melt(2.0));
        // upper lip, drawn up over the teeth; nostril rims
        o.push(l(j.head, m(4.0, -2.6, 7.6), m(20.5, -3.2, 2.6), 1.1, 0.9).belly(0.3).melt(1.2));
        o.push(l(j.head, m(18.2, 1.0, 2.0), m(20.0, 0.4, 2.7), 0.9, 0.7).melt(0.9));
        o.push(l(j.head, m(19.0, 1.0, 2.35), m(21.5, 0.5, 2.9), 0.40, 0.55).melt(0.35).cut());
        // eye socket
        o.push(Lump::ball(j.head, m(10.2, 1.7, 7.0), 1.75).melt(0.8).cut());
        // lids round the eye
        o.push(l(j.head, m(8.7, 2.7, 6.0), m(12.0, 2.5, 5.7), 0.55, 0.50).belly(0.25).melt(0.5));
        o.push(l(j.head, m(8.6, 0.6, 6.7), m(11.9, 0.7, 6.2), 0.55, 0.45).belly(0.2).melt(0.6));
        // lower jaw: two long bones that meet in an underbite, lip, chin
        o.push(l(j.jaw, m(-1.5, -6.0, 7.6), m(12.0, -8.4, 6.6), 2.6, 2.1).belly(0.4).melt(2.0));
        o.push(l(j.jaw, m(12.0, -8.4, 6.6), m(22.5, -7.4, 1.8), 2.1, 1.9).melt(2.0));
        o.push(l(j.jaw, m(4.0, -6.2, 7.6), m(22.0, -5.6, 2.8), 0.9, 0.8).belly(0.3).melt(1.0));
        // folds of the throat, from the jaw to the chest
        for k in 0..5 {
            let t = k as f32 / 4.0;
            let z = 1.4 + 6.2 * t;
            let y = 3.6 * t * t;
            o.push(l(j.jaw, m(14.0 - 4.0 * t, -10.4 + y * 0.6, z * 0.85), m(-2.0, -11.8 + y, z), 0.75, 0.9).belly(0.25).melt(0.9));
            o.push(l(j.neck[1], m(-2.0, -11.8 + y, z), m(-20.0, -16.8 + y, z * 1.05), 0.9, 0.9).belly(0.3).melt(0.9));
        }
        // barbels under the chin
        for (x, len) in [(17.0, 9.0), (11.0, 7.0), (5.0, 5.0)] {
            let a = m(x, -9.8, 3.6);
            let b = a + v(-1.0, -len * 0.55, 1.0 * s);
            o.push(l(j.jaw, a, b, 0.62, 0.42).melt(0.8));
            o.push(l(j.jaw, b, b + v(-1.4, -len * 0.45, 0.2 * s), 0.42, 0.16).melt(0.3));
        }
        // gill slits: cut in, with a raised lip before each
        for k in 0..5 {
            let x = -7.0 - 3.1 * k as f32;
            let r = 1.0 - 0.09 * k as f32;
            let (a, b) = (m(x, 3.4 - 0.55 * k as f32, 7.9 + 0.26 * k as f32), m(x - 2.0, -6.0 * r - 1.2, 8.6 + 0.30 * k as f32));
            o.push(l(j.neck[usize::from(k < 2)], a + v(-1.0, 0.0, 0.1 * s), b + v(-1.0, 0.0, 0.1 * s), 0.75, 0.75).belly(0.55).melt(1.0));
            o.push(l(j.neck[usize::from(k < 2)], a + v(0.5, -0.6, 0.6 * s), b + v(0.5, 0.6, 0.6 * s), 0.35, 0.35).belly(0.35).melt(0.5).cut());
        }
    }
    // floor of the mouth
    o.push(l(j.jaw, h(0.0, -9.2, 0.0), h(16.0, -9.4, 0.0), 5.6, 3.6).flat(Vec3::Y * 0.34).melt(2.0));
    // the mouth, open a little at rest
    o.push(l(j.jaw, h(3.0, -4.9, 0.0), h(24.0, -4.4, 0.0), 6.6, 3.2).flat(Vec3::Y * 0.24).melt(0.7).cut());

    for (n, side) in SIDES.into_iter().enumerate() {
        let m = |p: Vec3| mirror(p, side);
        let q = |x: f32, y: f32, z: f32| v(x, y, z * side);
        // ribs under thin hide, slanting back
        for k in 0..7 {
            let x = 13.0 + 4.6 * k as f32;
            let joint = if k < 2 { s0 } else if k < 5 { s1 } else { s2 };
            let r = 9.3 + 0.55 * k as f32;
            o.push(l(joint, q(x + 1.0, 33.0 + 0.4 * k as f32, r * 0.80), q(x - 2.4, 23.0 + 0.3 * k as f32, r * 1.03), 1.0, 0.8).belly(0.45).melt(1.6));
        }
        // breast and back muscles that pull the arm
        let a = j.arm[n];
        let (sh, el, wr) = (m(SHOULDER), m(ELBOW), m(WRIST));
        o.push(l(s2, q(51.0, 25.0, 3.0), q(50.0, 32.0, 14.0), 5.2, 3.6).belly(1.6).melt(2.6));
        o.push(l(s2, q(42.0, 24.0, 3.0), q(48.0, 32.0, 14.5), 4.4, 3.2).belly(1.4).melt(2.4));
        o.push(l(s1, q(16.0, 32.0, 7.6), q(43.0, 37.0, 13.6), 2.6, 3.8).belly(1.7).melt(2.6));
        o.push(l(s1, q(22.0, 25.0, 10.0), q(42.0, 32.0, 14.4), 2.0, 3.0).belly(1.2).melt(2.2));
        o.push(l(j.neck[0], q(66.0, 45.0, 5.4), q(47.0, 43.0, 10.0), 2.8, 3.4).belly(1.4).melt(2.4));
        // shoulder blade, its spine, and the cap of the shoulder in three heads
        o.push(l(a.blade, q(38.0, 43.0, 4.0), q(49.0, 39.0, 11.5), 3.4, 3.8).belly(0.8).melt(2.4));
        o.push(l(a.blade, q(39.0, 46.0, 5.0), q(51.0, 42.0, 13.0), 1.3, 1.5).melt(1.5));
        for (dx, dy, dz) in [(4.4, 1.0, 0.6), (0.0, 2.2, 3.6), (-4.6, 1.0, 1.6)] {
            o.push(l(a.upper, sh + q(dx, dy + 1.2, dz), sh.lerp(el, 0.62) + q(dx * 0.45, 0.5, dz * 0.7 + 1.0), 3.0, 1.4).belly(1.6).melt(1.7));
        }
        // upper arm: biceps before, three heads of triceps behind
        o.push(l(a.upper, sh, el, 5.0, 3.9).melt(2.0));
        o.push(l(a.upper, sh + q(4.0, -2.0, -0.5), el + q(4.4, 1.4, -0.6), 2.0, 1.5).belly(1.9).melt(1.3));
        o.push(l(a.upper, sh + q(-4.4, -2.0, 0.6), el + q(-2.6, 2.4, 0.4), 2.2, 1.7).belly(2.2).melt(1.3));
        o.push(l(a.upper, sh + q(-2.6, -2.4, 3.2), el + q(-1.4, 2.6, 2.8), 1.8, 1.4).belly(1.6).melt(1.2));
        // point of the elbow
        o.push(l(a.fore, el + q(-2.4, 1.0, 0.6), el + q(-0.4, -1.8, 0.4), 2.3, 2.4).melt(1.8));
        // forearm: heavy muscle near the elbow, cords towards the wrist
        o.push(l(a.fore, el, wr, 4.3, 2.8).melt(1.8));
        for (dx, dz, w) in [(3.0, 1.2, 1.9), (0.4, 3.0, 1.8), (-2.8, 1.4, 1.7), (-0.8, -2.8, 1.8), (2.4, -1.8, 1.5)] {
            o.push(l(a.fore, el + q(dx * 0.8, -0.8, dz), wr + q(dx * 0.55, 1.4, dz * 0.62), 1.7, 0.7).belly(w).melt(0.9));
        }
        // wrist, back of the hand, heel of the hand
        o.push(l(a.hand, wr + q(-1.6, -0.4, 0.0), wr + q(4.0, -1.8, 0.0), 3.3, 3.5).flat(Vec3::Y * 0.75).melt(1.8));
        o.push(l(a.hand, wr + q(-3.2, -3.2, -2.0), wr + q(-2.6, -3.4, 2.4), 1.9, 2.0).melt(1.4));
        for k in 0..5 {
            let f = finger(k).map(m);
            o.push(l(a.fingers[k][0], wr + (f[0] - wr) * 0.3 + v(0.0, 0.8, 0.0), f[0], 1.2, 1.5).melt(0.9));
            o.push(l(a.fingers[k][0], f[0], f[1], 1.55, 1.45).melt(0.8));
            o.push(l(a.fingers[k][1], f[1], f[2], 1.45, 0.95).melt(0.7));
            // knuckle pads
            o.push(Lump::ball(a.fingers[k][0], f[0] + v(0.0, 0.6, 0.0), 1.45).melt(0.8));
            o.push(Lump::ball(a.fingers[k][1], f[1] + v(0.0, 0.35, 0.0), 1.45).melt(0.7));
            if k < 4 {
                // webs: thin sheets that sag between the fingers
                let g = finger(k + 1).map(m);
                for t in 0..4 {
                    let t = 0.15 + 0.62 * t as f32 / 3.0;
                    let on = |f: &[Vec3; 3]| if t < 0.45 { f[0].lerp(f[1], t / 0.45) } else { f[1].lerp(f[2], (t - 0.45) / 0.55) };
                    let (p, r) = (on(&f), on(&g));
                    let mid = (p + r) * 0.5 - v(0.0, 0.7, 0.0);
                    for (joint, p) in [(a.fingers[k][usize::from(t > 0.45)], p), (a.fingers[k + 1][usize::from(t > 0.45)], r)] {
                        o.push(l(joint, p, mid, 1.9, 1.5).flat(Vec3::Y * 0.30).melt(0.9));
                    }
                }
            }
        }
        // hind limb: smaller, folded, the thigh sunk in the flank
        let g = j.leg[n];
        let (hi, kn, an) = (m(HIP), m(KNEE), m(ANKLE));
        o.push(l(j.hips, q(-6.0, 32.0, 4.0), hi + q(-2.0, 1.0, 2.0), 4.2, 4.6).belly(1.0).melt(2.6));
        o.push(l(g.thigh, hi, kn, 6.0, 4.0).belly(0.8).melt(2.6));
        o.push(l(g.thigh, hi + q(2.6, 2.6, 2.0), kn + q(0.6, 2.4, 0.6), 2.4, 1.6).belly(1.7).melt(1.5));
        o.push(l(g.thigh, hi + q(-2.0, -2.0, 2.6), kn + q(-2.8, -1.0, 0.8), 2.2, 1.5).belly(1.6).melt(1.5));
        o.push(Lump::ball(g.shin, kn + q(1.2, 0.8, 0.4), 2.6).melt(1.6));
        o.push(l(g.shin, kn, an, 3.7, 2.2).melt(1.6));
        o.push(l(g.shin, kn + q(-2.2, -0.6, 0.6), an + q(-1.8, 2.4, 0.2), 1.6, 0.8).belly(1.7).melt(1.1));
        o.push(l(g.foot, an + q(-2.4, -2.0, 0.0), an + q(3.0, -2.2, 0.0), 2.4, 2.4).flat(Vec3::Y * 0.8).melt(1.5));
        for k in 0..4 {
            let t = toe(k).map(m);
            o.push(l(g.toes[k], t[0], t[1], 1.45, 0.95).belly(0.2).melt(0.9));
            if k < 3 {
                let u = toe(k + 1).map(m);
                for f in [0.2, 0.42, 0.62] {
                    o.push(l(g.toes[k], t[0].lerp(t[1], f), u[0].lerp(u[1], f) - v(0.0, 0.3, 0.0), 1.5, 1.5).flat(Vec3::Y * 0.3).melt(0.8));
                }
            }
        }
        // hide that hangs from the elbow to the flank, and from the thigh
        o.push(l(s1, q(30.0, 21.0, 12.0), q(38.0, 25.0, 17.0), 1.6, 2.6).belly(0.6).melt(3.0));
        o.push(l(s0, q(16.0, 20.0, 10.0), q(9.0, 18.0, 13.0), 1.6, 2.4).melt(3.0));
    }
    // tail: a flattened eel's tail with muscles in bands, and a fin above and below
    for k in 0..9 {
        let (t, u) = (k as f32 / 9.0, (k + 1) as f32 / 9.0);
        let (a, b) = (tail_at(k), tail_at(k + 1));
        let (ra, rb) = (tail_thick(t), tail_thick(u));
        let joint = j.tail[k];
        let before = if k == 0 { j.hips } else { j.tail[k - 1] };
        o.push(l(joint, a, b, ra, rb).melt(3.0));
        o.push(l(before, a.lerp(tail_at(k.saturating_sub(1)), 0.4), a, ra, ra).melt(3.0));
        for s in SIDES {
            o.push(l(joint, a + v(0.0, ra * 0.35, ra * 0.62 * s), b + v(0.0, rb * 0.30, rb * 0.62 * s), ra * 0.42, rb * 0.42).melt(1.2));
            o.push(l(joint, a + v(0.0, -ra * 0.4, ra * 0.60 * s), b + v(0.0, -rb * 0.4, rb * 0.60 * s), ra * 0.40, rb * 0.40).melt(1.2));
        }
        for i in 0..4 {
            let [foot, tip] = ray(4 * k + i);
            o.push(l(joint, foot, tip, 0.60, 0.20).melt(0.7));
        }
    }
    for side in SIDES {
        for k in 0..6 {
            let [a, b, c] = frill(k).map(|p| mirror(p, side));
            o.push(l(j.neck[usize::from(k < 3)], a, b, 0.85, 0.55).melt(1.2));
            o.push(l(j.neck[usize::from(k < 3)], b, c, 0.55, 0.16).melt(0.4));
        }
    }
    o
}

/// Cheap conservative check for whether `bd - relief(p) * stout` can have a different sign from `bd`.
/// Guaranteed never to return `false` when a sign change is mathematically possible.
fn relief_can_flip(p: Vec3, bd: f32) -> bool {
    let top = ((p.y - (24.0 + 0.32 * p.x.clamp(-40.0, 70.0))) / 9.0).clamp(0.0, 1.0) * f32::from(p.x > -60.0);
    if bd < 0.0 {
        let q = v(p.x, p.y, p.z.abs());
        let joints = [(ELBOW, 9.0f32), (WRIST, 6.5), (KNEE, 8.0), (ANKLE, 6.0), (SHOULDER + v(-2.0, -8.0, -1.0), 9.0), (v(64.0, 38.0, 6.0), 15.0)];
        let bent: f32 = joints
            .iter()
            .map(|(c, r)| {
                let d2 = (q - *c).length_squared();
                if d2 < r * r { 1.0 - d2.sqrt() / r } else { 0.0 }
            })
            .fold(0.0, f32::max);
        let lo = -0.29 - 0.16 * top - 0.42 * bent.sqrt() - 1e-4;
        bd >= lo
    } else {
        let base_hi = 0.03 + 0.21 * top + 1e-4;
        if bd <= base_hi {
            return true;
        }
        let q = v(p.x, p.y, p.z.abs());
        let patch = (noise(q * 0.09 + 5.0) - 0.42).max(0.0);
        bd <= base_hi + 1.6 * patch
    }
}

/// Folds where limbs bend, scutes on the back, pebbled hide elsewhere: metres out of the surface.
fn relief(p: Vec3) -> f32 {
    let q = v(p.x, p.y, p.z.abs());
    let warp = v(noise(q * 0.21), noise(q * 0.21 + 31.0), noise(q * 0.21 + 67.0)) * 2.4;
    // creases run round the limbs and the neck, close together at the joints
    let near = |c: Vec3, r: f32| {
        let d2 = (q - c).length_squared();
        if d2 < r * r { 1.0 - d2.sqrt() / r } else { 0.0 }
    };
    let joints = [(ELBOW, 9.0), (WRIST, 6.5), (KNEE, 8.0), (ANKLE, 6.0), (SHOULDER + v(-2.0, -8.0, -1.0), 9.0), (v(64.0, 38.0, 6.0), 15.0)];
    let bent: f32 = joints.iter().map(|(c, r)| near(*c, *r)).fold(0.0, f32::max);
    let mut d = if bent > 0.0 {
        let along = (q + warp).dot(v(0.55, 0.80, 0.10));
        let crease = 1.0 - (along * 2.3).sin().abs().powf(0.35);
        -0.42 * bent.sqrt() * crease.powf(1.5)
    } else {
        0.0
    };
    // long shallow wrinkles everywhere
    let r = noise((q + warp * 1.4) * v(0.55, 1.15, 0.55));
    d -= 0.26 * (1.0 - ((r - 0.5) * 6.0).abs()).max(0.0);
    // scutes along the back and the outside of the arms
    let top = ((p.y - (24.0 + 0.32 * p.x.clamp(-40.0, 70.0))) / 9.0).clamp(0.0, 1.0) * f32::from(p.x > -60.0);
    if top > 0.0 {
        let (_, seam) = cells((q + warp * 0.5) * v(0.30, 0.42, 0.42));
        d += top * (0.40 * (seam * 4.5).min(1.0) - 0.16);
    }
    let (_, fine) = cells((q + warp * 0.3) * 0.95);
    d += (0.06 - 0.03 * top) * (fine * 5.0).min(1.0) - 0.03;
    // warts in patches
    let patch = (noise(q * 0.09 + 5.0) - 0.42).max(0.0);
    if patch > 0.0 {
        let dot = cells_nearest(q * 0.36 + 11.0);
        d += 0.40 * (1.0 - dot * 3.4).max(0.0) * patch * 4.0;
    }
    d.clamp(-0.9, 1.4)
}

fn horn(j: &Joints) -> Vec<Lump> {
    let mut o = Vec::new();
    let mut spike = |joint, a: Vec3, b: Vec3, r: f32, bow: Vec3| {
        let mid = a.lerp(b, 0.5) + bow;
        o.push(Lump::new(joint, a, mid, r, r * 0.62).melt(r * 0.3));
        o.push(Lump::new(joint, mid, b, r * 0.62, r * 0.10).melt(r * 0.3));
    };
    let h = |x: f32, y: f32, z: f32| HEAD + v(x, y, z);
    for (n, side) in SIDES.into_iter().enumerate() {
        let m = |p: Vec3| mirror(p, side);
        for k in 0..5 {
            let f = finger(k).map(m);
            let way = (f[2] - f[1]).normalize();
            spike(j.arm[n].fingers[k][1], f[2] + v(0.0, 0.2, 0.0) - way * 0.3, f[2] + v(way.x, 0.0, way.z) * 3.6 - v(0.0, 0.95, 0.0), 0.85, v(0.0, 0.45, 0.0));
        }
        for k in 0..4 {
            let t = toe(k).map(m);
            let way = (t[1] - t[0]).normalize();
            spike(j.leg[n].toes[k], t[1] - way * 0.3, t[1] + v(way.x, 0.0, way.z) * 2.4 - v(0.0, 0.8, 0.0), 0.75, v(0.0, 0.3, 0.0));
        }
        // needle teeth, no two alike; the lower ones stand outside the lip
        for k in 0..13 {
            let t = k as f32 / 12.0;
            let r = noise(v(k as f32 * 7.3, 3.0 * n as f32, 0.5));
            let bend = |t: f32, a: f32, b: f32| a + (b - a) * t.powf(1.7);
            let up = h(5.0 + 15.4 * t, -3.0 - 0.3 * t, side * bend(t, 7.3, 1.2));
            let low = h(5.5 + 16.8 * t, -6.0 + 0.6 * t, side * bend(t, 7.5, 1.2));
            let long = 1.3 + 4.6 * r * r + 2.2 * t * (0.4 + r);
            let way = v(0.25 * t, 0.0, 0.10 * side);
            spike(j.head, up, up + v(way.x - 0.5, -long, -way.z), 0.36 + 0.10 * r, v(0.25, 0.0, 0.0));
            spike(j.jaw, low, low + v(way.x - 0.4, long * 1.12, way.z), 0.38 + 0.10 * r, v(0.35, 0.0, 0.1 * side));
        }
    }
    o
}

fn eyes(j: &Joints) -> Vec<Lump> {
    SIDES.map(|s| Lump::ball(j.head, HEAD + v(10.2, 1.65, 5.75 * s), 1.65)).to_vec()
}

fn mouth(j: &Joints) -> Vec<Lump> {
    let h = |x: f32, y: f32, z: f32| HEAD + v(x, y, z);
    let mut o = vec![
        // tongue and the lining of the cheeks
        Lump::new(j.jaw, h(1.0, -6.6, 0.0), h(15.0, -6.5, 0.0), 3.6, 2.0).flat(Vec3::Y * 0.45).melt(1.0),
        Lump::new(j.head, h(1.0, -2.5, 0.0), h(17.0, -2.9, 0.0), 6.4, 2.6).flat(Vec3::Y * 0.20).melt(1.0),
    ];
    for s in SIDES {
        o.push(Lump::new(j.jaw, h(1.0, -4.0, 6.6 * s), h(2.4, -6.5, 6.8 * s), 1.2, 1.2).melt(1.0));
    }
    o
}

/// Ray `i` of the tail's fin: foot and tip.
fn ray(i: usize) -> [Vec3; 2] {
    let f = i as f32 / 36.0;
    let k = (i / 4).min(8);
    let p = tail_at(k).lerp(tail_at(k + 1), (i - 4 * k) as f32 / 4.0);
    let r = tail_thick(f);
    let tall = 11.5 * (f * 3.0).min(1.0) * (1.0 - 0.45 * f) + 0.8;
    let foot = p + v(0.0, r * 0.8, 0.0);
    [foot, foot + v(-4.2, tall, 0.0)]
}

/// Ray `k` of the frill that stands behind the head and closes over the gills.
fn frill(k: usize) -> [Vec3; 3] {
    let t = k as f32 / 5.0;
    let a = 1.05 - 2.0 * t;
    let root = HEAD + v(-5.5 - 1.2 * t, 7.0 * a.sin() - 0.6, 8.0 * a.cos() + 0.6);
    let long = 17.0 - 10.0 * (t - 0.25).abs();
    let way = v(-0.72, 0.75 * a.sin(), 0.62 * a.cos() + 0.18).normalize();
    [root, root + way * long * 0.5, root + (way + v(-0.10, 0.0, -0.06)) * long]
}

/// Thin sheets between the rays.
fn fins(j: &Joints) -> Vec<Lump> {
    let mut o = Vec::new();
    let mut sheet = |ja: usize, jb: usize, a: [Vec3; 2], b: [Vec3; 2], short: f32| {
        // a sheet of round rods laid side by side, scalloped at the free edge
        let n = 5;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            let sag = 1.0 - short * 4.0 * t * (1.0 - t);
            let (p, q) = (a[0].lerp(b[0], t), a[1].lerp(b[1], t));
            let half = (a[1].lerp(a[0], 0.3) - b[1].lerp(b[0], 0.3)).length() / n as f32 * 0.75;
            let way = (a[1] - a[0]).cross(b[0] - a[0]).normalize_or(Vec3::Z);
            let wide = half.max(0.5);
            o.push(Lump::new(if t < 0.5 { ja } else { jb }, p, p.lerp(q, sag), wide, wide).flat(way * (0.16 / wide)).melt(0.35));
        }
    };
    for i in 0..35 {
        sheet(j.tail[(i / 4).min(8)], j.tail[((i + 1) / 4).min(8)], ray(i), ray(i + 1), 0.16);
    }
    for side in SIDES {
        for k in 0..5 {
            let (a, b) = (frill(k).map(|p| mirror(p, side)), frill(k + 1).map(|p| mirror(p, side)));
            let (ja, jb) = (j.neck[usize::from(k < 3)], j.neck[usize::from(k + 1 < 3)]);
            sheet(ja, jb, [a[0], a[2]], [b[0], b[2]], 0.22);
        }
    }
    o
}

fn gills(j: &Joints) -> Vec<Lump> {
    let mut o = Vec::new();
    for s in SIDES {
        for k in 0..5 {
            let x = -7.0 - 3.1 * k as f32;
            let r = 1.0 - 0.09 * k as f32;
            let (a, b) = (HEAD + v(x + 0.5, 2.2 - 0.55 * k as f32, (7.6 + 0.26 * k as f32) * s), HEAD + v(x - 1.5, -5.0 * r - 0.8, (8.2 + 0.30 * k as f32) * s));
            o.push(Lump::new(j.neck[usize::from(k < 2)], a, b, 0.5, 0.5).belly(0.45).melt(0.3));
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_whole_and_stands_on_the_ground() {
        let u = Undertow::grow(1.0);
        assert_eq!(u.parts.len(), 6);
        let skin = &u.parts[0];
        let low = skin.rest.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        assert!((-1.5..1.5).contains(&low), "lowest skin at {low} m");
        assert!(u.parts.iter().all(|p| p.indices.iter().all(|i| (*i as usize) < p.rest.len()) && !p.indices.is_empty()));
        assert!(skin.joints.iter().flatten().all(|k| (*k as usize) < u.skeleton.joints.len()));
    }

    #[test]
    fn grow_guards_invalid_cell_sizes() {
        let (_, joints) = Undertow::bones();
        for cell in [0.0, -1.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let u = Undertow::grow(cell);
            assert_eq!(u.parts.len(), PARTS);
            for (k, p) in u.parts.iter().enumerate() {
                assert!(p.rest.is_empty(), "part {k} for cell={cell} had {} verts", p.rest.len());
                assert!(p.normal.is_empty());
                assert!(p.indices.is_empty());
            }
            // Directly exercise the Fin part where `cell * (0.25 / cell).min(0.75)` previously turned positive for negative `cell`.
            let fin = Undertow::grow_part(&joints, 5, cell);
            assert_eq!(fin.hide, Hide::Fin);
            assert!(fin.rest.is_empty(), "fin for cell={cell} had {} verts", fin.rest.len());
        }
    }

    #[test]
    fn undertow_vertex_normal_parity_and_bench() {
        use std::collections::HashMap;
        use std::hint::black_box;
        use std::time::Instant;
        use bevy_math::IVec3;
        use rayon::prelude::*;

        // Unmodified baseline implementation for exact vertex/normal equivalence and BEFORE->AFTER timing.
        fn orig_distance(l: &Lump, p: Vec3) -> f32 {
            let d = l.b - l.a;
            let l2 = d.length_squared();
            let t = if l2 > 0.0 { ((p - l.a).dot(d) / l2).clamp(0.0, 1.0) } else { 0.0 };
            let mut off = p - l.a - d * t;
            let r = l.ra + (l.rb - l.ra) * t + l.belly * (4.0 * t * (1.0 - t)).powf(0.8);
            let Some(f) = l.flat else { return off.length() - r };
            let thin = f.length().max(1e-3);
            let n = f / thin;
            off += n * off.dot(n) * (1.0 / thin - 1.0);
            let k0 = off.length();
            let across = off - n * off.dot(n) * (1.0 - 1.0 / thin);
            let k1 = across.length();
            if k1 > 1e-4 && k0 > 1e-4 { k0 * (k0 - r) / k1 } else { (k0 - r) * thin.min(1.0) }
        }
        fn orig_melt(a: f32, b: f32, k: f32) -> f32 {
            let h = (k - (a - b).abs()).max(0.0) / k.max(1e-4);
            a.min(b) - h * h * k * 0.25
        }
        fn orig_body<'a>(lumps: impl Iterator<Item = &'a Lump>, p: Vec3) -> f32 {
            let (mut d, mut cut) = (f32::MAX, Vec::new());
            for l in lumps {
                if l.hollow {
                    cut.push(l);
                } else {
                    let own = orig_distance(l, p);
                    d = if d == f32::MAX { own } else { orig_melt(d, own, l.melt) };
                }
            }
            for l in cut {
                d = -orig_melt(-d, orig_distance(l, p), l.melt);
            }
            d
        }
        fn orig_hash(p: [i32; 3], s: u32) -> f32 {
            let h = (p[0] as u32).wrapping_mul(0x8da6_b343) ^ (p[1] as u32).wrapping_mul(0xd816_3841) ^ (p[2] as u32).wrapping_mul(0xcb1a_b31f) ^ s.wrapping_mul(0x9e37_79b9);
            let h = (h ^ (h >> 13)).wrapping_mul(0x5bd1_e995);
            ((h ^ (h >> 15)) & 0xffff) as f32 / 65535.0
        }
        fn orig_noise(p: Vec3) -> f32 {
            let c = p.floor();
            let f = p - c;
            let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
            let i = [c.x as i32, c.y as i32, c.z as i32];
            let at = |x: i32, y: i32, z: i32| orig_hash([i[0] + x, i[1] + y, i[2] + z], 7);
            let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
            let row = |y, z| l(at(0, y, z), at(1, y, z), f.x);
            l(l(row(0, 0), row(1, 0), f.y), l(row(0, 1), row(1, 1), f.y), f.z)
        }
        fn orig_cells(p: Vec3) -> (f32, f32) {
            let c = p.floor();
            let i = [c.x as i32, c.y as i32, c.z as i32];
            let (mut d1, mut d2) = (9.0f32, 9.0f32);
            for k in 0..27 {
                let g = [i[0] + k % 3 - 1, i[1] + k / 3 % 3 - 1, i[2] + k / 9 - 1];
                let q = Vec3::new(g[0] as f32 + orig_hash(g, 1), g[1] as f32 + orig_hash(g, 2), g[2] as f32 + orig_hash(g, 3));
                let d = (q - p).length();
                if d < d1 { (d1, d2) = (d, d1); } else { d2 = d2.min(d); }
            }
            (d1, (d2 - d1) * 0.5)
        }
        fn orig_relief(p: Vec3) -> f32 {
            let q = v(p.x, p.y, p.z.abs());
            let warp = v(orig_noise(q * 0.21), orig_noise(q * 0.21 + 31.0), orig_noise(q * 0.21 + 67.0)) * 2.4;
            let near = |c: Vec3, r: f32| (1.0 - (q - c).length() / r).max(0.0);
            let joints = [(ELBOW, 9.0), (WRIST, 6.5), (KNEE, 8.0), (ANKLE, 6.0), (SHOULDER + v(-2.0, -8.0, -1.0), 9.0), (v(64.0, 38.0, 6.0), 15.0)];
            let bent: f32 = joints.iter().map(|(c, r)| near(*c, *r)).fold(0.0, f32::max);
            let along = (q + warp).dot(v(0.55, 0.80, 0.10));
            let crease = 1.0 - (along * 2.3).sin().abs().powf(0.35);
            let mut d = -0.42 * bent.sqrt() * crease.powf(1.5);
            let r = orig_noise((q + warp * 1.4) * v(0.55, 1.15, 0.55));
            d -= 0.26 * (1.0 - ((r - 0.5) * 6.0).abs()).max(0.0);
            let top = ((p.y - (24.0 + 0.32 * p.x.clamp(-40.0, 70.0))) / 9.0).clamp(0.0, 1.0) * f32::from(p.x > -60.0);
            let (_, seam) = orig_cells((q + warp * 0.5) * v(0.30, 0.42, 0.42));
            d += top * (0.40 * (seam * 4.5).min(1.0) - 0.16);
            let (_, fine) = orig_cells((q + warp * 0.3) * 0.95);
            d += (0.06 - 0.03 * top) * (fine * 5.0).min(1.0) - 0.03;
            let (dot, _) = orig_cells(q * 0.36 + 11.0);
            d += 0.40 * (1.0 - dot * 3.4).max(0.0) * (orig_noise(q * 0.09 + 5.0) - 0.42).max(0.0) * 4.0;
            d.clamp(-0.9, 1.4)
        }
        fn orig_stout(lumps: &[Lump], p: Vec3) -> f32 {
            let (mut sum, mut all) = (0.0, 1e-6);
            for l in lumps.iter().filter(|l| !l.hollow) {
                let w = (-(orig_distance(l, p).max(-1.0)) * 2.0).exp();
                let r = (l.ra.min(l.rb) + 0.5 * l.belly) * l.flat.map_or(1.0, |f| f.length().min(1.0));
                sum += w * ((r - 0.35) / 2.4).clamp(0.0, 1.0);
                all += w;
            }
            sum / all
        }
        fn orig_hold(lumps: &[Lump], p: Vec3) -> ([u16; 4], [f32; 4]) {
            let mut by: Vec<(usize, f32)> = Vec::new();
            for l in lumps.iter().filter(|l| !l.hollow) {
                let size = (l.ra.max(l.rb) + l.belly).max(0.2);
                let w = (-(orig_distance(l, p).max(-size) / (0.22 * size + 0.4))).exp();
                match by.iter_mut().find(|b| b.0 == l.joint) {
                    Some(b) => b.1 = b.1.max(w),
                    None => by.push((l.joint, w)),
                }
            }
            by.sort_by(|a, b| b.1.total_cmp(&a.1));
            by.truncate(4);
            let sum: f32 = by.iter().map(|b| b.1).sum::<f32>().max(1e-20);
            let (mut j, mut w) = ([0u16; 4], [0.0; 4]);
            for (k, b) in by.iter().enumerate() {
                j[k] = b.0 as u16;
                w[k] = b.1 / sum;
            }
            if by.is_empty() { w[0] = 1.0; }
            (j, w)
        }
        fn orig_grow_part(joints: &Joints, k: usize, cell: f32) -> Skinned {
            const N: i32 = 8;
            let corner = |k: usize| IVec3::new((k & 1) as i32, (k >> 1 & 1) as i32, (k >> 2 & 1) as i32);
            let (hide, lumps, fine) = match k {
                0 => (Hide::Skin, flesh(joints), 1.0),
                1 => (Hide::Horn, horn(joints), 0.55),
                2 => (Hide::Eye, eyes(joints), 0.4),
                3 => (Hide::Mouth, mouth(joints), 0.8),
                4 => (Hide::Glow, gills(joints), 0.6),
                _ => (Hide::Fin, fins(joints), (0.25 / cell).min(0.75)),
            };
            let h = cell * fine;
            let has_r = k == 0;
            let reach = lumps.iter().map(|l| l.melt).fold(0.0, f32::max);
            let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
            for l in lumps.iter().filter(|l| !l.hollow) {
                let (c, r) = l.bound();
                lo = lo.min(c - r - reach);
                hi = hi.max(c + r + reach);
            }
            let wide = h * N as f32;
            let (b0, b1) = ((lo / wide).floor().as_ivec3(), (hi / wide).ceil().as_ivec3());
            let relief_f = |p: Vec3| if has_r { orig_relief(p) } else { 0.0 };
            let corners: Vec<IVec3> = (b0.z..b1.z).flat_map(|z| (b0.y..b1.y).flat_map(move |y| (b0.x..b1.x).map(move |x| IVec3::new(x, y, z)))).collect();
            let blocks: Vec<(IVec3, Vec<Lump>, Vec<f32>)> = corners
                .into_par_iter()
                .filter_map(|b| {
                    let mid = (b.as_vec3() + 0.5) * wide;
                    let round = wide * 0.87 + h;
                    let bl: Vec<Lump> = lumps.iter().filter(|l| {
                        let (c, r) = l.bound();
                        (c - mid).length() < r + round + l.melt + 2.0
                    }).copied().collect();
                    if bl.iter().all(|l| l.hollow) || orig_body(bl.iter(), mid).abs() > round * 1.8 + 2.0 { return None; }
                    let m = N + 1;
                    let d: Vec<f32> = (0..m * m * m).map(|k| {
                        let p = (b * N + IVec3::new(k % m, k / m % m, k / m / m)).as_vec3() * h;
                        let d = orig_body(bl.iter(), p);
                        if d.abs() < 3.0 { d - relief_f(p) * orig_stout(&bl, p) } else { d }
                    }).collect();
                    let first = d[0] < 0.0;
                    d.iter().any(|x| (*x < 0.0) != first).then_some((b * N, bl, d))
                })
                .collect();
            type RefPoint = (IVec3, Vec3, Vec3, [u16; 4], [f32; 4], f32);
            let at_fn = |d: &[f32], c: IVec3| d[(c.x + c.y * (N + 1) + c.z * (N + 1) * (N + 1)) as usize];
            let points: Vec<Vec<RefPoint>> = blocks
                .par_iter()
                .map(|(bc, bl, d)| {
                    let mut out = Vec::new();
                    for c in 0..N * N * N {
                        let c = IVec3::new(c % N, c / N % N, c / N / N);
                        let v: [f32; 8] = std::array::from_fn(|k| at_fn(d, c + corner(k)));
                        let (mut p, mut n) = (Vec3::ZERO, 0.0);
                        for a in 0..8 {
                            for axis in 0..3 {
                                let e = a | (1 << axis);
                                if e != a && (v[a] < 0.0) != (v[e] < 0.0) {
                                    let t = v[a] / (v[a] - v[e]);
                                    p += corner(a).as_vec3().lerp(corner(e).as_vec3(), t);
                                    n += 1.0;
                                }
                            }
                        }
                        if n == 0.0 { continue; }
                        let at = ((*bc + c).as_vec3() + p / n) * h;
                        let e = h * 0.5;
                        let f = |q: Vec3| orig_body(bl.iter(), q) - relief_f(q) * orig_stout(bl, at);
                        let g = Vec3::new(f(at + Vec3::X * e) - f(at - Vec3::X * e), f(at + Vec3::Y * e) - f(at - Vec3::Y * e), f(at + Vec3::Z * e) - f(at - Vec3::Z * e));
                        let (j, w) = orig_hold(bl, at);
                        let n = g.normalize_or(Vec3::Y);
                        let open = [0.5f32, 1.2, 2.6].iter().map(|s| (orig_body(bl.iter(), at + n * *s) / s).clamp(0.0, 1.0)).sum::<f32>() / 3.0;
                        out.push((*bc + c, at, n, j, w, open));
                    }
                    out
                })
                .collect();
            let mut out = Skinned { hide, ..Skinned::default() };
            let mut names: HashMap<IVec3, u32> = HashMap::with_capacity(points.iter().map(Vec::len).sum());
            for (c, p, n, j, w, open) in points.into_iter().flatten() {
                names.insert(c, out.rest.len() as u32);
                out.rest.push(p);
                out.normal.push(n);
                out.joints.push(j);
                out.weights.push(w);
                out.open.push(open);
            }
            out.indices = blocks.par_iter().flat_map_iter(|(bc, _, d)| {
                let names = &names;
                (0..N * N * N).flat_map(move |c| {
                    let c = IVec3::new(c % N, c / N % N, c / N / N);
                    (0..3).filter_map(move |axis| {
                        let step = IVec3::from_array(std::array::from_fn(|k| i32::from(k == axis)));
                        let (u, v) = (IVec3::from_array(std::array::from_fn(|k| i32::from(k == (axis + 1) % 3))), IVec3::from_array(std::array::from_fn(|k| i32::from(k == (axis + 2) % 3))));
                        let (s, e) = (at_fn(d, c) < 0.0, at_fn(d, c + step) < 0.0);
                        if s == e { return None; }
                        let g = *bc + c;
                        let q = [g - u - v, g - v, g, g - u].map(|x| names.get(&x).copied());
                        let [Some(a), Some(b), Some(c), Some(d)] = q else { return None };
                        Some(if s { [a, b, c, a, c, d] } else { [a, c, b, a, d, c] })
                    })
                })
            }).flatten_iter().collect();
            out
        }

        // Full 0.35 resolution in --release; coarse 1.0 in debug to keep debug test time fast.
        let cell = if cfg!(debug_assertions) { 1.0 } else { 0.35 };
        let (_, joints) = Undertow::bones();
        let mut before_ms = 0.0;
        let mut after_ms = 0.0;
        let mut max_v = 0.0f32;
        let mut max_n = 0.0f32;
        let mut max_o = 0.0f32;
        let mut max_w = 0.0f32;
        for k in 0..PARTS {
            let t0 = Instant::now();
            let base = black_box(orig_grow_part(&joints, k, black_box(cell)));
            before_ms += t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let opt = black_box(Undertow::grow_part(&joints, k, black_box(cell)));
            after_ms += t1.elapsed().as_secs_f64() * 1e3;

            assert_eq!(opt.rest.len(), base.rest.len(), "part {k} vert count mismatch");
            assert_eq!(opt.indices, base.indices, "part {k} index mismatch");
            for (a, b) in opt.rest.iter().zip(&base.rest) {
                max_v = max_v.max((*a - *b).abs().max_element());
            }
            for (a, b) in opt.normal.iter().zip(&base.normal) {
                max_n = max_n.max((*a - *b).abs().max_element());
            }
            for (a, b) in opt.open.iter().zip(&base.open) {
                max_o = max_o.max((*a - *b).abs());
            }
            for (a, b) in opt.weights.iter().zip(&base.weights) {
                for c in 0..4 {
                    max_w = max_w.max((a[c] - b[c]).abs());
                }
            }
        }
        eprintln!(
            "Undertow::grow({cell}) BEFORE={before_ms:.1}ms -> AFTER={after_ms:.1}ms ({:.2}x) | max_v={max_v:.3e} max_n={max_n:.3e} max_open={max_o:.3e} max_w={max_w:.3e}",
            before_ms / after_ms
        );
        assert!(max_v < 1e-5, "max vertex diff {max_v}");
        assert!(max_n < 1e-5, "max normal diff {max_n}");
        assert!(max_o < 1e-5, "max open diff {max_o}");
        assert!(max_w < 1e-5, "max weight diff {max_w}");
    }
}
