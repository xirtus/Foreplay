// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Foot anatomy: 26 bones plus the ends of tibia and fibula, five toes with
//! their own joints, the tendons that show on the foot (Achilles, tibialis
//! anterior, extensor hallucis longus, the four extensor digitorum longus
//! slips, the peroneals), the muscles that shape its edges (abductor hallucis,
//! abductor digiti minimi, flexor digitorum brevis, extensor digitorum brevis),
//! the fat pads under heel, ball, outer border and toe tips, and toenails.
//!
//! Placement is our own, from standard adult anatomy (proportions of foot
//! length and width; named guesses are marked GUESS). It is fitted to each
//! body's learned foot surface: length, width and outline per station come
//! from the body, so wide, narrow, small or large feet get matching anatomy.

use bevy_math::{Quat, Vec3};

use super::rig::PersonaRig;
use super::tissue::{Shape, Tied, Tissue, TissueGroup, TissueKind};

/// Left or right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    /// MHR joint-name prefix.
    #[must_use]
    pub fn prefix(self) -> &'static str {
        match self {
            Self::Left => "l_",
            Self::Right => "r_",
        }
    }
    /// +1 on the body's left (MHR +x), -1 on the right.
    #[must_use]
    pub fn sign(self) -> f32 {
        match self {
            Self::Left => 1.0,
            Self::Right => -1.0,
        }
    }
}

/// Reference foot length for the atlas numbers below, metres.
const REF_LENGTH: f32 = 0.25;
const STATIONS: usize = 48;

/// Where the foot is and how it is shaped, measured on one body.
#[derive(Debug, Clone, PartialEq)]
pub struct FootFrame {
    pub side: Side,
    /// Back of the heel, on the floor, at the foot's centre line.
    pub origin: Vec3,
    pub fwd: Vec3,
    pub up: Vec3,
    /// Points away from the body's midline.
    pub lat: Vec3,
    /// Heel to longest toe tip, metres.
    pub length: f32,
    /// Widest width across the ball, metres.
    pub width: f32,
    /// Per station along the length: lateral centre, half-width, top height.
    pub mid: Vec<f32>,
    pub half: Vec<f32>,
    pub top: Vec<f32>,
    /// Ankle (talocrural) joint centre.
    pub ankle: Vec3,
}

/// Joint indices the foot anatomy hangs on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FootJoints {
    pub lowleg: usize,
    pub talocrural: usize,
    pub subtalar: usize,
    pub midfoot: usize,
    /// Per toe (big toe first): metatarsophalangeal, proximal and distal
    /// interphalangeal (the big toe's middle entry is its one IP joint and its
    /// last is a stub at the same place).
    pub toes: [[usize; 3]; 5],
}

/// Per-toe atlas row, at the reference foot size.
struct ToeRow {
    /// Metatarsal head (MTP joint): fraction of length, fraction of half
    /// width (-1 = inner edge), height (m).
    mtp: (f32, f32, f32),
    /// Proximal and distal interphalangeal joints: (fraction of length, height).
    pip: (f32, f32),
    dip: (f32, f32),
    /// Toe tip (front of the pulp).
    tip: (f32, f32, f32),
    /// Soft-tissue radius over the proximal phalanx, at the tip.
    r_base: f32,
    r_tip: f32,
    /// Metatarsal base (fraction of length, fraction of half width, height)
    /// and shaft/head radius.
    mt_base: (f32, f32, f32),
    mt_r: f32,
}

// GUESS: adult proportions from standard anatomy plates and podiatry
// norms (first MTP ~72% of foot length, fifth ~65%, toes descending from the
// big toe ("Egyptian" foot), lesser toes curling slightly at the PIP).
const TOES: [ToeRow; 5] = [
    ToeRow { mtp: (0.725, -0.60, 0.019), pip: (0.865, 0.017), dip: (0.865, 0.017), tip: (0.995, -0.50, 0.011), r_base: 0.0118, r_tip: 0.0108, mt_base: (0.53, -0.42, 0.036), mt_r: 0.0078 },
    ToeRow { mtp: (0.735, -0.15, 0.0145), pip: (0.845, 0.0160), dip: (0.915, 0.0110), tip: (0.975, -0.10, 0.0068), r_base: 0.0078, r_tip: 0.0066, mt_base: (0.50, -0.12, 0.040), mt_r: 0.0045 },
    ToeRow { mtp: (0.712, 0.19, 0.0135), pip: (0.815, 0.0152), dip: (0.884, 0.0102), tip: (0.942, 0.19, 0.0064), r_base: 0.0074, r_tip: 0.0063, mt_base: (0.505, 0.12, 0.037), mt_r: 0.0043 },
    ToeRow { mtp: (0.686, 0.50, 0.0125), pip: (0.783, 0.0142), dip: (0.848, 0.0095), tip: (0.902, 0.46, 0.0061), r_base: 0.0071, r_tip: 0.0060, mt_base: (0.50, 0.35, 0.032), mt_r: 0.0042 },
    ToeRow { mtp: (0.652, 0.80, 0.0115), pip: (0.738, 0.0126), dip: (0.795, 0.0088), tip: (0.850, 0.72, 0.0058), r_base: 0.0069, r_tip: 0.0058, mt_base: (0.47, 0.70, 0.022), mt_r: 0.0042 },
];


/// Lateral placement (fraction of half-width) of each toe at its MTP joint
/// and at its tip: the toes are packed side by side across the ball, touching,
/// widest first, and gather a little toward the second toe at the tips.
fn toe_lanes() -> [(f32, f32); 5] {
    let widths: [f32; 5] = core::array::from_fn(|i| {
        let spread = if i == 0 { 0.40 } else { 0.30 };
        let shrink = if i == 0 { 0.78 } else { 0.82 };
        2.0 * (spread + shrink) * TOES[i].r_base
    });
    let total: f32 = widths.iter().sum();
    // Fraction of the ball half-width the toes fill (they reach the edges).
    let fill = 1.9;
    let mut at = -fill * 0.5;
    let mut out = [(0.0, 0.0); 5];
    for i in 0..5 {
        let w = widths[i] / total * fill;
        let c = at + w * 0.5;
        at += w;
        out[i] = (c, c);
    }
    let gather = out[1].0;
    for o in &mut out {
        o.1 = o.0 + (gather - o.0) * 0.16;
    }
    out
}

fn horizontal(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z).normalize_or(Vec3::Z)
}

impl FootFrame {
    /// Measures the foot of `body` (positions from the shape space, grounded).
    ///
    /// # Panics
    /// Panics if the rig lacks MHR's foot joints.
    #[must_use]
    pub fn measure(rig: &PersonaRig, body: &[Vec3], joints: &[Vec3], side: Side) -> Self {
        let pf = side.prefix();
        let j = |n: &str| rig.joint(&format!("{pf}{n}")).expect("MHR foot joint");
        let ankle = joints[j("talocrural")];
        let ball = joints[j("ball")];
        let fwd = horizontal(ball - ankle);
        let up = Vec3::Y;
        let lat = up.cross(fwd) * side.sign();
        // Vertices of this foot below mid-shin.
        let floor = body.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let local: Vec<(f32, f32, f32)> = body
            .iter()
            .filter_map(|p| {
                let d = *p - Vec3::new(ankle.x, floor, ankle.z);
                let (f, u, l) = (d.dot(fwd), d.y, d.dot(lat));
                (u < 0.10 && l.abs() < 0.09 && f > -0.15 && f < 0.30).then_some((f, u, l))
            })
            .collect();
        let back = local.iter().map(|v| v.0).fold(f32::MAX, f32::min);
        let front = local.iter().map(|v| v.0).fold(f32::MIN, f32::max);
        let length = (front - back).max(0.12);
        let mut lo = [f32::MAX; STATIONS];
        let mut hi = [f32::MIN; STATIONS];
        let mut top = vec![0.0_f32; STATIONS];
        for &(f, u, l) in &local {
            let s = ((f - back) / length * STATIONS as f32) as usize;
            let s = s.min(STATIONS - 1);
            if u < 0.06 {
                lo[s] = lo[s].min(l);
                hi[s] = hi[s].max(l);
            }
            top[s] = top[s].max(u);
        }
        let mut mid = vec![0.0; STATIONS];
        let mut half = vec![0.0; STATIONS];
        for s in 0..STATIONS {
            if lo[s] < hi[s] {
                mid[s] = 0.5 * (lo[s] + hi[s]);
                half[s] = 0.5 * (hi[s] - lo[s]);
            }
        }
        // Fill empty stations from neighbours.
        for s in 1..STATIONS {
            if half[s] == 0.0 {
                mid[s] = mid[s - 1];
                half[s] = half[s - 1];
            }
        }
        let width = half.iter().copied().fold(0.0, f32::max) * 2.0;
        let origin = Vec3::new(ankle.x, floor, ankle.z) + fwd * back;
        Self { side, origin, fwd, up, lat, length, width, mid, half, top, ankle }
    }

    fn station(&self, s: f32) -> usize {
        ((s * STATIONS as f32) as usize).min(STATIONS - 1)
    }

    /// Scale of the atlas heights and radii for this foot.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.length / REF_LENGTH
    }

    /// Point at fraction `s` of the length, fraction `t` of the half-width
    /// (-1 inner edge, +1 outer edge; forefoot points use the ball's width),
    /// height `h` at the reference size.
    #[must_use]
    pub fn at(&self, s: f32, t: f32, h: f32) -> Vec3 {
        let st = self.station(s.min(0.66));
        self.origin
            + self.fwd * (s * self.length)
            + self.lat * (self.mid[st] + t * self.half[st] * 0.94)
            + self.up * (h * self.scale())
    }

    /// Lateral half-width at the ball.
    #[must_use]
    pub fn ball_half(&self) -> f32 {
        self.half[self.station(0.66)]
    }
}

/// Adds toe joints (MTP, PIP, DIP for each toe) to the rig and the fitted
/// joint list. Returns the foot's joint indices.
///
/// # Panics
/// Panics if the rig lacks MHR's foot joints.
pub fn add_toe_joints(rig: &mut PersonaRig, joints: &mut Vec<Vec3>, frame: &FootFrame) -> FootJoints {
    let pf = frame.side.prefix();
    let j = |rig: &PersonaRig, n: &str| rig.joint(&format!("{pf}{n}")).expect("MHR foot joint");
    let lowleg = j(rig, "lowleg");
    let talocrural = j(rig, "talocrural");
    let subtalar = j(rig, "subtalar");
    let midfoot = j(rig, "transversetarsal");
    let mut toes = [[0usize; 3]; 5];
    for (i, row) in TOES.iter().enumerate() {
        let (t0, t1) = toe_lanes()[i];
        let mtp = frame.at(row.mtp.0, t0, row.mtp.2);
        let t_at = |s: f32| t0 + (t1 - t0) * ((s - row.mtp.0) / (row.tip.0 - row.mtp.0));
        let pip = frame.at(row.pip.0, t_at(row.pip.0), row.pip.1);
        let dip = frame.at(row.dip.0, t_at(row.dip.0), row.dip.1);
        let name = |k: &str| format!("{pf}toe{}_{k}", i + 1);
        let a = rig.push_joint(&name("mtp"), midfoot, mtp);
        let b = rig.push_joint(&name("pip"), a, pip);
        let c = rig.push_joint(&name("dip"), b, dip);
        joints.extend_from_slice(&[mtp, pip, dip]);
        toes[i] = [a, b, c];
    }
    FootJoints { lowleg, talocrural, subtalar, midfoot, toes }
}

/// How lean or soft the body is; drives cover thickness and fat pads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TissueParams {
    /// Body fat fraction (0.08 very lean .. 0.45 heavy).
    pub body_fat: f32,
    /// Muscle size multiplier (0.8 .. 1.4).
    pub muscle: f32,
}

impl Default for TissueParams {
    fn default() -> Self {
        Self { body_fat: 0.22, muscle: 1.0 }
    }
}

impl TissueParams {
    /// Fat under thin skin (back of the foot or hand), metres.
    #[must_use]
    pub fn thin_cover(&self) -> f32 {
        0.0012 + self.body_fat.clamp(0.05, 0.6) * 0.0075
    }
    /// How far the learned surface is pulled in so tissue shows.
    #[must_use]
    pub fn shrink(&self) -> f32 {
        (0.0034 - self.body_fat.clamp(0.05, 0.6) * 0.0055).max(0.0006)
    }
    fn pad(&self) -> f32 {
        0.85 + self.body_fat.clamp(0.05, 0.6) * 0.9
    }
}

/// Builds the foot's tissues for a measured frame and its joints.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn foot_tissues(frame: &FootFrame, fj: &FootJoints, rig: &PersonaRig, joints: &[Vec3], p: TissueParams) -> Vec<Tissue> {
    let sc = frame.scale();
    let thin = p.thin_cover();
    let pad = p.pad();
    let m = p.muscle;
    let out = std::cell::RefCell::new(Vec::new());
    let tied = |pt: Vec3, joint: usize| Tied { rest: pt, joint };
    let at = |s: f32, t: f32, h: f32| frame.at(s, t, h);
    let ankle = frame.ankle;
    let (fw, up, lat) = (frame.fwd, frame.up, frame.lat);
    let rel = |f: f32, u: f32, l: f32| ankle + fw * (f * sc) + up * (u * sc) + lat * (l * sc);
    let body = TissueGroup::Body;
    let rot = foot_rot(frame);
    let chain = |name: &'static str, kind: TissueKind, group: TissueGroup, pts: &[(Vec3, usize, f32)], cover: f32| {
        out.borrow_mut().push(Tissue {
            name,
            kind,
            group,
            shape: Shape::Chain {
                points: pts.iter().map(|&(pt, j, _)| tied(pt, j)).collect(),
                radii: pts.iter().map(|&(_, _, r)| r * sc).collect(),
            },
            cover,
            activation: 0.0,
        });
    };
    let (leg, talus, calc, mid) = (fj.lowleg, fj.talocrural, fj.subtalar, fj.midfoot);

    // --- Bones -----------------------------------------------------------
    chain("tibia", TissueKind::Bone, body, &[
        (rel(0.002, 0.004, -0.004), leg, 0.0165),
        (rel(0.004, 0.05, -0.002), leg, 0.0130),
        (rel(0.006, 0.10, 0.0), leg, 0.0120),
    ], 0.004 + thin);
    chain("medial malleolus", TissueKind::Bone, body, &[
        (rel(0.003, 0.008, -0.017), leg, 0.0080),
        (rel(0.002, -0.006, -0.0185), leg, 0.0062),
    ], thin + 0.0015);
    chain("fibula and lateral malleolus", TissueKind::Bone, body, &[
        (rel(-0.012, -0.017, 0.024), leg, 0.0062),
        (rel(-0.010, -0.002, 0.025), leg, 0.0085),
        (rel(-0.014, 0.04, 0.022), leg, 0.0070),
        (rel(-0.016, 0.10, 0.020), leg, 0.0060),
    ], thin);
    out.borrow_mut().push(Tissue {
        name: "talus",
        kind: TissueKind::Bone,
        group: body,
        shape: Shape::Ellipsoid {
            center: tied(rel(0.004, -0.010, 0.0), talus),
            rotation: rot,
            radii: Vec3::new(0.019, 0.014, 0.016) * sc,
        },
        cover: 0.003 + thin,
        activation: 0.0,
    });
    chain("calcaneus", TissueKind::Bone, body, &[
        (at(0.055, 0.05, 0.031), calc, 0.0175),
        (at(0.17, 0.20, 0.030), calc, 0.0155),
        (at(0.31, 0.45, 0.024), calc, 0.0120),
    ], 0.003 + thin);
    chain("talar neck and head", TissueKind::Bone, body, &[
        (rel(0.010, -0.012, -0.002), talus, 0.012),
        (at(0.41, -0.30, 0.046), talus, 0.0115),
    ], 0.004 + thin);
    out.borrow_mut().push(Tissue {
        name: "navicular",
        kind: TissueKind::Bone,
        group: body,
        shape: Shape::Chain { points: vec![tied(at(0.44, -0.30, 0.046), mid), tied(at(0.425, -0.80, 0.036), mid)], radii: vec![0.010 * sc, 0.0075 * sc] },
        cover: thin + 0.001,
        activation: 0.0,
    });
    chain("cuboid", TissueKind::Bone, body, &[
        (at(0.40, 0.40, 0.027), mid, 0.012),
        (at(0.46, 0.62, 0.024), mid, 0.010),
    ], 0.004 + thin);
    chain("cuneiforms", TissueKind::Bone, body, &[
        (at(0.505, -0.62, 0.036), mid, 0.0105),
        (at(0.51, -0.25, 0.044), mid, 0.0095),
        (at(0.505, 0.08, 0.040), mid, 0.0095),
    ], 0.002 + thin);
    for (i, row) in TOES.iter().enumerate() {
        let base = at(row.mt_base.0, row.mt_base.1, row.mt_base.2);
        let head = joints[fj.toes[i][0]];
        let shaft = base.lerp(head, 0.55) + up * (0.002 * sc);
        let r = row.mt_r;
        let head_r = if i == 0 { 0.0068 } else { 0.0060 };
        chain(["first metatarsal", "second metatarsal", "third metatarsal", "fourth metatarsal", "fifth metatarsal"][i], TissueKind::Bone, body, &[
            (base, mid, r * 1.45),
            (shaft, mid, r),
            (head, mid, head_r),
        ], 0.0015 + thin);
    }
    // Interossei, lumbricals and forefoot fat fill the spaces between the
    // metatarsals (the forefoot is a solid block, not five sticks).
    {
        let heads: Vec<Vec3> = (0..5).map(|i| joints[fj.toes[i][0]]).collect();
        let shafts: Vec<Vec3> = (0..5)
            .map(|i| at(TOES[i].mt_base.0, TOES[i].mt_base.1, TOES[i].mt_base.2).lerp(heads[i], 0.6))
            .collect();
        chain("interossei and forefoot fat (heads)", TissueKind::Muscle, body, &[
            (heads[0] - fw * (0.004 * sc) - up * (0.002 * sc) + lat * (0.004 * sc), mid, 0.0100),
            (heads[2] - fw * (0.004 * sc) - up * (0.003 * sc), mid, 0.0095),
            (heads[4] - fw * (0.003 * sc) - up * (0.001 * sc), mid, 0.0080),
        ], 0.0015);
        // The inner border runs smoothly from the arch over the ball.
        chain("medial forefoot fat", TissueKind::Fat, body, &[
            (at(0.50, -0.58, 0.024), mid, 0.0130),
            (at(0.60, -0.66, 0.0215), mid, 0.0125),
            (at(0.69, -0.70, 0.0190), mid, 0.0120),
            (heads[0] + fw * (0.010 * sc), mid, 0.0105),
        ], 0.0015);
        // The web: skin and fat bridge the toe roots well past the joints, so
        // only the front half of each toe stands free.
        let web = |i: usize, ahead: f32| heads[i] + fw * (ahead * sc) - up * (0.001 * sc);
        chain("toe web", TissueKind::Fat, body, &[
            (web(0, 0.012) + lat * (0.006 * sc), mid, 0.0080),
            (web(1, 0.017), mid, 0.0076),
            (web(2, 0.016), mid, 0.0072),
            (web(3, 0.014), mid, 0.0068),
            (web(4, 0.010), mid, 0.0062),
        ], 0.0010);
        chain("interossei (shafts)", TissueKind::Muscle, body, &[
            (shafts[0], mid, 0.0115),
            (shafts[2] - up * (0.002 * sc), mid, 0.0120),
            (shafts[4], mid, 0.0090),
        ], 0.0015);
    }
    // Sesamoids of the big toe and the pad under them.
    out.borrow_mut().push(Tissue {
        name: "hallux sesamoids and pad",
        kind: TissueKind::Fat,
        group: body,
        shape: Shape::Ellipsoid {
            center: tied(joints[fj.toes[0][0]].with_y(frame.origin.y + 0.0095 * sc) + lat * (0.003 * sc), mid),
            rotation: rot,
            radii: Vec3::new(0.016, 0.0095 * pad, 0.012) * sc,
        },
        cover: 0.0,
        activation: 0.0,
    });
    // Fifth metatarsal tuberosity: the bump on the outer edge.
    out.borrow_mut().push(Tissue {
        name: "fifth metatarsal tuberosity",
        kind: TissueKind::Bone,
        group: body,
        shape: Shape::Ellipsoid { center: tied(at(0.455, 0.93, 0.019), mid), rotation: Quat::IDENTITY, radii: Vec3::splat(0.0075 * sc) },
        cover: thin,
        activation: 0.0,
    });

    // --- Toes: phalanges, soft tissue, pulps, nails -------------------------
    for (i, row) in TOES.iter().enumerate() {
        let g = TissueGroup::Digit(i as u8);
        let [jm, jp, jd] = fj.toes[i];
        let mtp = joints[jm];
        let pip = joints[jp];
        let dip = joints[jd];
        let tip = at(row.tip.0, toe_lanes()[i].1, row.tip.2);
        let tip_c = tip - fw * (row.r_tip * 0.95 * sc);
        let (rb, rt) = (row.r_base, row.r_tip);
        // Soft tissue of the toe: two side-by-side sleeves make it wider than
        // tall, like a real toe (the big toe flatter still).
        let tip_joint = if i == 0 { jp } else { jd };
        let mut pts = vec![
            (mtp + up * (0.0015 * sc), jm, rb * if i == 0 { 0.96 } else { 1.04 }),
            (mtp.lerp(pip, 0.5) + up * (0.0010 * sc), jm, rb * 0.99),
            (pip, jp, rb * 0.96),
        ];
        if i != 0 {
            pts.push((pip.lerp(dip, 0.5) - up * (0.0003 * sc), jp, rt * 0.94));
            pts.push((dip, jd, rt * 0.99));
        }
        pts.push((tip_c, tip_joint, rt * 1.0));
        let side_dir = |a: Vec3, b: Vec3| (b - a).cross(up).normalize_or(lat);
        let (spread, shrink) = if i == 0 { (0.40, 0.78) } else { (0.30, 0.82) };
        for sgn in [-1.0_f32, 1.0] {
            let n = pts.len();
            let sleeve: Vec<(Vec3, usize, f32)> = (0..n)
                .map(|k| {
                    let (a, b) = if k + 1 < n { (pts[k].0, pts[k + 1].0) } else { (pts[k - 1].0, pts[k].0) };
                    let r = pts[k].2;
                    let taper = if k + 1 == n { 0.55 } else { 1.0 };
                    (pts[k].0 + side_dir(a, b) * (sgn * spread * taper * r * sc) - up * (0.12 * r * sc), pts[k].1, r * shrink)
                })
                .collect();
            chain(["big toe", "second toe", "third toe", "fourth toe", "fifth toe"][i], TissueKind::Muscle, g, &sleeve, 0.0);
        }
        // Knuckle (head of the proximal phalanx) on top of the toe.
        let kn = pip;
        out.borrow_mut().push(Tissue {
            name: "toe knuckle",
            kind: TissueKind::Bone,
            group: g,
            shape: Shape::Ellipsoid { center: tied(kn + up * (rb * 0.30 * sc), jm), rotation: rot, radii: Vec3::new(0.62, 0.42, 0.55) * (rb * sc) },
            cover: 0.0008 + thin * 0.5,
            activation: 0.0,
        });
        // Pulp under the tip: soft, spreads on the floor.
        let last = if i == 0 { pip } else { dip };
        let pulp_c = last.lerp(tip_c, 0.62) - up * (rt * 0.32 * sc);
        out.borrow_mut().push(Tissue {
            name: "toe pulp",
            kind: TissueKind::Fat,
            group: g,
            shape: Shape::Ellipsoid { center: tied(pulp_c, tip_joint), rotation: rot, radii: Vec3::new(0.92, 0.72, 0.85) * (rt * sc * pad.sqrt()) },
            cover: 0.0,
            activation: 0.0,
        });
        // Nail over the last phalanx.
        let n_len = (tip_c - last).length() * if i == 0 { 0.62 } else { 0.52 };
        let n_tip = tip_c + fw * (rt * 0.55 * sc) + up * (rt * 0.20 * sc);
        let n_base = n_tip - (n_tip - (last + up * (rt * 0.62 * sc))).normalize() * n_len;
        out.borrow_mut().push(Tissue {
            name: if i == 0 { "big toenail" } else { "toenail" },
            kind: TissueKind::Nail,
            group: g,
            shape: Shape::Nail {
                base: tied(n_base + up * (rt * 0.58 * sc), tip_joint),
                tip: tied(n_tip + up * (rt * 0.42 * sc), tip_joint),
                up: Vec3::Y,
                half_width: rt * sc * if i == 0 { 0.66 } else { 0.58 },
                thickness: 0.0011 * sc,
                curve: rt * sc * 1.25,
            },
            cover: 0.0,
            activation: 0.0,
        });
    }

    // --- Fat pads -----------------------------------------------------------
    let heel = at(0.135, 0.02, 0.0135);
    out.borrow_mut().push(Tissue {
        name: "heel fat pad",
        kind: TissueKind::Fat,
        group: body,
        shape: Shape::Ellipsoid { center: tied(heel, calc), rotation: rot, radii: Vec3::new(0.033, 0.0125 * pad, 0.026) * sc },
        cover: 0.0,
        activation: 0.0,
    });
    // Ball pad along the oblique line of the metatarsal heads.
    let b0 = joints[fj.toes[0][0]];
    let b4 = joints[fj.toes[4][0]];
    let line = (b4 - b0).with_y(0.0).normalize_or(lat);
    let ball_rot = Quat::from_mat3(&bevy_math::Mat3::from_cols(line, up, line.cross(up)));
    let ball_c = b0.lerp(b4, 0.45).with_y(frame.origin.y + 0.0085 * sc) - fw * (0.004 * sc);
    out.borrow_mut().push(Tissue {
        name: "ball fat pad",
        kind: TissueKind::Fat,
        group: body,
        shape: Shape::Ellipsoid { center: tied(ball_c, mid), rotation: ball_rot, radii: Vec3::new((b4 - b0).length() * 0.62, 0.0088 * pad * sc, 0.0175 * sc) },
        cover: 0.0,
        activation: 0.0,
    });
    chain("outer border pad", TissueKind::Fat, body, &[
        (at(0.22, 0.62, 0.0085), calc, 0.0085 * pad),
        (at(0.45, 0.78, 0.0080), mid, 0.0080 * pad),
        (at(0.60, 0.70, 0.0085), mid, 0.0085 * pad),
    ], 0.0);

    // --- Muscles of the sole and edges -------------------------------------
    chain("abductor hallucis", TissueKind::Muscle, body, &[
        (at(0.10, -0.62, 0.024), calc, 0.0085 * m),
        (at(0.36, -0.86, 0.021), mid, 0.0115 * m),
        (at(0.62, -0.86, 0.017), mid, 0.0070 * m),
    ], 0.002 + thin * 0.6);
    chain("abductor digiti minimi", TissueKind::Muscle, body, &[
        (at(0.10, 0.62, 0.018), calc, 0.0075 * m),
        (at(0.38, 0.88, 0.0145), mid, 0.0080 * m),
        (at(0.60, 0.86, 0.0115), mid, 0.0055 * m),
    ], 0.002 + thin * 0.6);
    chain("flexor digitorum brevis", TissueKind::Muscle, body, &[
        (at(0.16, 0.05, 0.017), calc, 0.0095 * m),
        (at(0.40, 0.05, 0.0145), mid, 0.0115 * m),
        (at(0.62, 0.05, 0.0125), mid, 0.0080 * m),
    ], 0.004);
    out.borrow_mut().push(Tissue {
        name: "extensor digitorum brevis",
        kind: TissueKind::Muscle,
        group: body,
        shape: Shape::Chain {
            points: vec![tied(at(0.33, 0.55, 0.036), calc), tied(at(0.45, 0.40, 0.043), mid), tied(at(0.55, 0.15, 0.040), mid)],
            radii: vec![0.0075 * sc * m, 0.0090 * sc * m, 0.0045 * sc * m],
        },
        cover: thin,
        activation: 0.0,
    });

    // --- Tendons ------------------------------------------------------------
    chain("Achilles tendon", TissueKind::Tendon, body, &[
        (at(0.035, 0.05, 0.036), calc, 0.0055),
        (rel(-0.043, 0.0, 0.003), leg, 0.0052),
        (rel(-0.040, 0.045, 0.002), leg, 0.0060),
        (rel(-0.036, 0.085, 0.0), leg, 0.0085),
    ], thin * 0.8);
    chain("tibialis anterior tendon", TissueKind::Tendon, body, &[
        (at(0.51, -0.72, 0.031), mid, 0.0030),
        (at(0.43, -0.58, 0.046), mid, 0.0034),
        (rel(0.030, 0.000, -0.012), leg, 0.0036),
        (rel(0.028, 0.045, -0.009), leg, 0.0040),
        (rel(0.024, 0.085, -0.006), leg, 0.0060),
    ], thin * 0.9);
    // Extensor hallucis longus: ankle front to the big toe's last joint.
    let toe1 = fj.toes[0];
    chain("extensor hallucis longus tendon", TissueKind::Tendon, TissueGroup::Body, &[
        (rel(0.031, 0.060, -0.002), leg, 0.0028),
        (rel(0.034, 0.002, -0.004), leg, 0.0024),
        (at(0.50, -0.50, 0.047), mid, 0.0022),
        (joints[toe1[0]] + up * (TOES[0].r_base * 0.80 * sc), toe1[0], 0.0020),
    ], thin * 0.6);
    // Same tendon over the big toe (digit group, so it never webs across).
    chain("extensor hallucis longus tendon (toe)", TissueKind::Tendon, TissueGroup::Digit(0), &[
        (joints[toe1[0]] + up * (TOES[0].r_base * 0.85 * sc), toe1[0], 0.0019),
        (joints[toe1[1]] + up * (TOES[0].r_base * 0.80 * sc) - fw * (0.004 * sc), toe1[0], 0.0016),
    ], 0.0004);
    for (k, (tj, row)) in fj.toes.iter().zip(&TOES).enumerate().skip(1) {
        chain("extensor digitorum longus tendon", TissueKind::Tendon, body, &[
            (rel(0.030, 0.050, 0.006), leg, 0.0018),
            (rel(0.033, 0.000, 0.004 + 0.002 * k as f32), leg, 0.0017),
            (at(0.52, row.mtp.1 * 0.7 - 0.05, 0.043 - 0.003 * k as f32), mid, 0.0016),
            (joints[tj[0]] + up * (row.r_base * 0.85 * sc), tj[0], 0.0015),
        ], thin * 0.6);
    }
    chain("peroneus longus and brevis tendons", TissueKind::Tendon, body, &[
        (rel(-0.024, 0.075, 0.019), leg, 0.0055),
        (rel(-0.024, 0.010, 0.026), leg, 0.0048),
        (rel(-0.016, -0.022, 0.028), talus, 0.0042),
        (at(0.32, 0.92, 0.022), calc, 0.0038),
        (at(0.45, 0.94, 0.020), mid, 0.0034),
    ], thin * 0.8);
    chain("tibialis posterior and flexor tendons", TissueKind::Tendon, body, &[
        (rel(-0.016, 0.035, -0.014), leg, 0.0036),
        (rel(-0.016, 0.000, -0.019), leg, 0.0034),
        (rel(-0.002, -0.022, -0.021), talus, 0.0030),
        (at(0.42, -0.80, 0.031), mid, 0.0026),
    ], thin + 0.016);
    let _ = rig;
    out.into_inner()
}

fn foot_rot(frame: &FootFrame) -> Quat {
    // Local x = forward, y = up, z = forward x up.
    Quat::from_mat3(&bevy_math::Mat3::from_cols(frame.fwd, frame.up, frame.fwd.cross(frame.up)))
}
