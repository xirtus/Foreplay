// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hand anatomy: the knuckles (metacarpal heads) and the bumps over the
//! finger joints, the metacarpal ridges, the extensor tendons that fan over
//! the back of the hand (and the thumb's long and short extensors that frame
//! the anatomical snuffbox), the first dorsal interosseous, thenar and
//! hypothenar muscles, the end of the ulna and the radial styloid, the wrist
//! flexor tendons, the back-of-hand veins, finger and palm pads, and nails.
//!
//! The learned body already has five separate fingers with their own joints
//! (MHR's hand), but its skin is a smooth glove. Here every tissue is placed
//! relative to that glove: a tendon sits just under the measured back-of-hand
//! surface, a knuckle just under the skin over its joint, so any hand size or
//! shape gets matching anatomy. The glove is pulled in a little (more on lean
//! bodies) and the tissue shows through it; nothing may stand out more than
//! a millimetre past it.
//!
//! Placement fractions are our own, from standard adult hand anatomy; named
//! guesses are marked GUESS.

use bevy_math::{Affine3A, Mat3, Quat, Vec3};

use super::field::{mesh_sdf, surface_nets, Fade, Grid, SkinField};
use super::foot::{Side, TissueParams};
use super::rig::PersonaRig;
use super::tissue::{Shape, Tied, Tissue, TissueGroup, TissueKind};
use super::{nail_mask, settle_skin, smooth_weights, ExtremitySkin};

/// Wrist joint to middle fingertip of the reference hand, metres.
const REF_LENGTH: f32 = 0.175;
const FINGERS: [&str; 5] = ["thumb", "index", "middle", "ring", "pinky"];

/// Where the hand is and which way it faces, measured on one body.
#[derive(Debug, Clone, PartialEq)]
pub struct HandFrame {
    pub side: Side,
    /// Wrist joint centre.
    pub wrist: Vec3,
    /// From the wrist toward the middle finger's knuckle.
    pub along: Vec3,
    /// Out of the back of the hand.
    pub dorsal: Vec3,
    /// Toward the thumb side (radial).
    pub radial: Vec3,
    /// Wrist joint to middle fingertip along the finger, metres.
    pub length: f32,
}

impl HandFrame {
    /// Scale of the reference sizes for this hand.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.length / REF_LENGTH
    }
    /// Local coordinates (along, dorsal, radial) of `p`, metres.
    #[must_use]
    pub fn local(&self, p: Vec3) -> Vec3 {
        let d = p - self.wrist;
        Vec3::new(d.dot(self.along), d.dot(self.dorsal), d.dot(self.radial))
    }
    fn axes(&self) -> Mat3 {
        Mat3::from_cols(self.along, self.dorsal, self.radial)
    }
}

/// Joint indices the hand anatomy hangs on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandJoints {
    pub forearm: usize,
    pub wrist: usize,
    /// Thumb carpometacarpal base (MHR `thumb0`) and pinky CMC (`pinky0`).
    pub thumb_base: usize,
    pub pinky_base: usize,
    /// Per finger (thumb first): the four joints along it. Fingers:
    /// knuckle (MCP), middle (PIP), end (DIP) joints and the tip. Thumb:
    /// carpometacarpal, MCP, IP and the tip.
    pub fingers: [[usize; 4]; 5],
}

impl HandJoints {
    /// Looks the hand joints up in an MHR rig.
    ///
    /// # Panics
    /// Panics if the rig lacks MHR's hand joints.
    #[must_use]
    pub fn find(rig: &PersonaRig, side: Side) -> Self {
        let pf = side.prefix();
        let j = |n: &str| rig.joint(&format!("{pf}{n}")).expect("MHR hand joint");
        let fingers = core::array::from_fn(|i| {
            let f = FINGERS[i];
            [j(&format!("{f}1")), j(&format!("{f}2")), j(&format!("{f}3")), j(&format!("{f}_null"))]
        });
        Self { forearm: j("lowarm"), wrist: j("wrist"), thumb_base: j("thumb0"), pinky_base: j("pinky0"), fingers }
    }
}

/// Hand anatomy fitted to one body.
#[derive(Debug, Clone, PartialEq)]
pub struct HandAnatomy {
    pub frame: HandFrame,
    pub joints: HandJoints,
    pub tissues: Vec<Tissue>,
    pub params: TissueParams,
    /// Along-the-arm position (negative: up the forearm) where the new skin
    /// hands over to the body mesh.
    pub cut: f32,
    /// Local box (along, dorsal, radial) around the rest hand.
    lo: Vec3,
    hi: Vec3,
}

/// The learned surface of the rest hand, for placing tissue under it.
struct Glove {
    g: Grid,
}

impl Glove {
    fn sdf(&self, p: Vec3) -> f32 {
        self.g.sample(p, 0.03)
    }
    /// Where a ray from `p` (inside) along `dir` leaves the skin.
    fn exit(&self, p: Vec3, dir: Vec3) -> Option<Vec3> {
        let dir = dir.normalize();
        if self.sdf(p) > 0.0 {
            // Start outside: step back inward first (up to 3 cm).
            let mut t = 0.0;
            while t < 0.03 {
                t += 0.0005;
                if self.sdf(p - dir * t) < 0.0 {
                    return self.exit(p - dir * t, dir);
                }
            }
            return None;
        }
        let (mut a, mut b) = (0.0_f32, 0.0_f32);
        let mut found = false;
        while b < 0.06 {
            b += 0.0005;
            if self.sdf(p + dir * b) >= 0.0 {
                found = true;
                break;
            }
            a = b;
        }
        if !found {
            return None;
        }
        for _ in 0..12 {
            let m = 0.5 * (a + b);
            if self.sdf(p + dir * m) < 0.0 {
                a = m;
            } else {
                b = m;
            }
        }
        Some(p + dir * (0.5 * (a + b)))
    }
    /// A point `depth` under the skin, found by a ray from `p` along `dir`
    /// (falls back to `p` if the ray misses).
    fn under(&self, p: Vec3, dir: Vec3, depth: f32) -> Vec3 {
        self.exit(p, dir).map_or(p, |s| s - dir.normalize() * depth)
    }
}

fn rot_from(x: Vec3, up: Vec3) -> Quat {
    let x = x.normalize_or(Vec3::X);
    let y = up.reject_from(x).normalize_or(Vec3::Y);
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
}

impl HandAnatomy {
    /// Fits the hand anatomy to `body` (with its `faces`) and the fitted
    /// `joints` (from [`PersonaRig::fit_joints`]).
    #[must_use]
    pub fn new(rig: &PersonaRig, body: &[Vec3], faces: &[[u32; 3]], joints: &[Vec3], side: Side, params: TissueParams) -> Self {
        let hj = HandJoints::find(rig, side);
        let w = joints[hj.wrist];
        let along = (joints[hj.fingers[2][0]] - w).normalize();
        let radial = (joints[hj.fingers[1][0]] - joints[hj.fingers[4][0]]).reject_from(along).normalize();
        let dorsal = radial.cross(along) * side.sign();
        let m = &hj.fingers[2];
        let length = (joints[m[0]] - w).length()
            + (joints[m[1]] - joints[m[0]]).length()
            + (joints[m[2]] - joints[m[1]]).length()
            + (joints[m[3]] - joints[m[2]]).length() * 1.35;
        let frame = HandFrame { side, wrist: w, along, dorsal, radial, length };
        let sc = frame.scale();
        let cut = -0.07 * sc;
        // Box around the hand from its joints.
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for f in &hj.fingers {
            for &j in f {
                let l = frame.local(joints[j]);
                lo = lo.min(l);
                hi = hi.max(l);
            }
        }
        lo = Vec3::new(cut - 0.012, lo.y - 0.035, lo.z - 0.035);
        hi = Vec3::new(hi.x + 0.03, hi.y + 0.035, hi.z + 0.03);
        let mut hand = Self { frame, joints: hj, tissues: Vec::new(), params, cut, lo, hi };
        let mut g = hand.grid(0.001, 0.0);
        let tris = hand.body_tris(body, faces);
        mesh_sdf(&mut g, body, &tris, 0.03);
        let glove = Glove { g };
        let radii = hand.finger_radii(body, joints);
        hand.tissues = hand_tissues(&hand.frame, &hand.joints, joints, &radii, &glove, params);
        hand
    }

    /// Mean soft-tissue radius of each finger segment on the learned body.
    fn finger_radii(&self, body: &[Vec3], joints: &[Vec3]) -> [[f32; 3]; 5] {
        let segs: Vec<(usize, usize, Vec3, Vec3)> = (0..5)
            .flat_map(|f| (0..3).map(move |s| (f, s)))
            .map(|(f, s)| (f, s, joints[self.joints.fingers[f][s]], joints[self.joints.fingers[f][s + 1]]))
            .collect();
        let mut acc = [[(0.0_f32, 0u32); 3]; 5];
        let seg_d = |p: Vec3, a: Vec3, b: Vec3| {
            let ab = b - a;
            let u = (p - a).dot(ab) / ab.length_squared().max(1e-9);
            (u, (a + ab * u.clamp(0.0, 1.0) - p).length())
        };
        for &p in body {
            if (p - self.frame.wrist).length() > 0.25 {
                continue;
            }
            let mut best = (f32::MAX, 0, 0, 0.0);
            for &(f, s, a, b) in &segs {
                let (u, d) = seg_d(p, a, b);
                if d < best.0 {
                    best = (d, f, s, u);
                }
            }
            let (d, f, s, u) = best;
            if d < 0.016 && (0.25..=0.75).contains(&u) {
                acc[f][s].0 += d;
                acc[f][s].1 += 1;
            }
        }
        core::array::from_fn(|f| core::array::from_fn(|s| if acc[f][s].1 > 0 { acc[f][s].0 / acc[f][s].1 as f32 } else { 0.007 }))
    }

    fn grid(&self, voxel: f32, grow: f32) -> Grid {
        Grid::new(self.frame.wrist, self.frame.axes(), self.lo - Vec3::splat(grow), self.hi + Vec3::splat(grow), voxel, 0.0)
    }

    fn in_region(&self, p: Vec3, margin: f32) -> bool {
        let l = self.frame.local(p);
        l.x > self.cut - margin
            && (p - self.frame.wrist).length() < 0.32
            && l.cmpgt(self.lo - Vec3::splat(margin)).all()
            && l.cmplt(self.hi + Vec3::splat(margin)).all()
    }

    fn body_tris(&self, body: &[Vec3], faces: &[[u32; 3]]) -> Vec<[u32; 3]> {
        faces.iter().copied().filter(|t| t.iter().all(|&i| self.in_region(body[i as usize], 0.04))).collect()
    }

    /// True for body-mesh vertices the new skin replaces (hand and wrist).
    #[must_use]
    pub fn replaces(&self, p: Vec3) -> bool {
        self.in_region(p, 0.0) && self.frame.local(p).x > self.cut
    }

    /// Body-mesh faces to keep when drawing with the new skin.
    #[must_use]
    pub fn keep_body_face(&self, body: &[Vec3], f: [u32; 3]) -> bool {
        !f.iter().all(|&i| self.replaces(body[i as usize]))
    }

    /// The skin field for posed joints; `posed_body` is the body mesh posed
    /// by the same joints.
    #[must_use]
    pub fn field(&self, world: &[Affine3A], posed_body: &[Vec3], faces: &[[u32; 3]], voxel: f32) -> SkinField {
        let sc = self.frame.scale();
        let mut g = self.grid(voxel, 0.05);
        let tris = self.body_tris(posed_body, faces);
        mesh_sdf(&mut g, posed_body, &tris, 0.012);
        let back = -self.frame.along;
        SkinField {
            tissues: self.tissues.iter().map(|t| t.pose(world, None)).collect(),
            body: Some(g),
            // GUESS: the hand's glove is pulled in less than the foot's sock
            // (it already has separate fingers).
            shrink: self.params.shrink() * 0.75,
            allow: 0.0009 * sc,
            k_limit: 0.0025 * sc,
            shrink_taper: Some(Fade { origin: self.frame.wrist, dir: back, start: -self.cut - 0.045 * sc, end: -self.cut - 0.012 * sc }),
            fade: None,
            k_body: 0.0045 * sc,
            k_digit: 0.0028 * sc,
            k_join: 0.0016 * sc,
            floor: None,
            limit_digits: true,
        }
    }

    /// Meshes the rest-pose skin and gives it skin weights (copied from the
    /// nearest learned-body vertex: the learned hand already has every
    /// finger joint).
    #[must_use]
    pub fn build_skin(&self, rig: &PersonaRig, joints: &[Vec3], body: &[Vec3], faces: &[[u32; 3]], voxel: f32) -> ExtremitySkin {
        let world = rig.world_transforms(joints, &[]);
        let field = self.field(&world, body, faces, voxel);
        let (positions, indices, nail) = self.mesh(&field, voxel, 0.0);
        let mut skin = ExtremitySkin { positions, indices, nail, ..Default::default() };
        self.weigh(&mut skin, rig, body);
        smooth_weights(&mut skin, 6);
        skin
    }

    fn mesh(&self, field: &SkinField, voxel: f32, grow: f32) -> (Vec<Vec3>, Vec<u32>, Vec<f32>) {
        let mut g = self.grid(voxel, grow);
        field.sample_into(&mut g);
        let (pos, idx) = surface_nets(&g);
        let keep = |p: Vec3| self.frame.local(p).x >= self.cut;
        let mut used = vec![false; pos.len()];
        let mut tris = Vec::new();
        for t in idx.chunks_exact(3) {
            if t.iter().any(|&i| keep(pos[i as usize])) {
                tris.extend_from_slice(t);
                for &i in t {
                    used[i as usize] = true;
                }
            }
        }
        let mut remap = vec![u32::MAX; pos.len()];
        let mut positions = Vec::new();
        for (i, p) in pos.iter().enumerate() {
            if used[i] {
                remap[i] = positions.len() as u32;
                positions.push(*p);
            }
        }
        let indices: Vec<u32> = tris.iter().map(|&i| remap[i as usize]).collect();
        let nail = nail_mask(field, &positions);
        (positions, indices, nail)
    }

    fn weigh(&self, skin: &mut ExtremitySkin, rig: &PersonaRig, body: &[Vec3]) {
        let cell = 0.005;
        let key = |p: Vec3| ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32, (p.z / cell).floor() as i32);
        let mut map: std::collections::HashMap<(i32, i32, i32), Vec<u32>> = std::collections::HashMap::new();
        for (i, p) in body.iter().enumerate() {
            if self.in_region(*p, 0.03) {
                map.entry(key(*p)).or_default().push(i as u32);
            }
        }
        let k = rig.influences;
        for &p in &skin.positions {
            let (kx, ky, kz) = key(p);
            let mut best = (f32::MAX, 0u32);
            for r in 1..5 {
                for dz in -r..=r {
                    for dy in -r..=r {
                        for dx in -r..=r {
                            if let Some(list) = map.get(&(kx + dx, ky + dy, kz + dz)) {
                                for &vi in list {
                                    let d = (body[vi as usize] - p).length_squared();
                                    if d < best.0 {
                                        best = (d, vi);
                                    }
                                }
                            }
                        }
                    }
                }
                if best.0 < f32::MAX {
                    break;
                }
            }
            let vi = best.1 as usize;
            let mut merged: Vec<(u32, f32)> = (0..k)
                .map(|s| (rig.skin_joint[vi * k + s], rig.skin_weight[vi * k + s]))
                .filter(|e| e.1 > 0.0)
                .collect();
            merged.sort_by(|a, b| b.1.total_cmp(&a.1));
            merged.truncate(4);
            let sum: f32 = merged.iter().map(|e| e.1).sum::<f32>().max(1e-6);
            let mut js = [0u32; 4];
            let mut ws = [0.0f32; 4];
            for (s, e) in merged.iter().enumerate() {
                js[s] = e.0;
                ws[s] = e.1 / sum;
            }
            skin.joints.push(js);
            skin.weights.push(ws);
        }
    }

    /// Meshes the posed skin afresh (clean for any pose; offline bakes and
    /// stills). Returns positions, triangles and the nail mask.
    #[must_use]
    pub fn posed_mesh(&self, world: &[Affine3A], posed_body: &[Vec3], faces: &[[u32; 3]], voxel: f32) -> (Vec<Vec3>, Vec<u32>, Vec<f32>) {
        let field = self.field(world, posed_body, faces, voxel);
        self.mesh(&field, voxel, 0.045)
    }

    /// Poses the rest skin (same topology): linear blend, then settled onto
    /// the posed tissue.
    #[must_use]
    pub fn pose_skin(&self, skin: &ExtremitySkin, world: &[Affine3A], posed_body: &[Vec3], faces: &[[u32; 3]], voxel: f32) -> Vec<Vec3> {
        let field = self.field(world, posed_body, faces, voxel);
        settle_skin(skin, world, &field)
    }
}

/// Builds the hand's tissues under the learned glove.
#[allow(clippy::too_many_lines)]
fn hand_tissues(f: &HandFrame, hj: &HandJoints, joints: &[Vec3], radii: &[[f32; 3]; 5], glove: &Glove, p: TissueParams) -> Vec<Tissue> {
    let sc = f.scale();
    let thin = p.thin_cover() * 0.7; // GUESS: the back of the hand is thinner than the top of the foot
    let pad = 0.85 + p.body_fat.clamp(0.05, 0.6) * 0.9;
    let m = p.muscle;
    let lean = (1.0 - (p.body_fat.clamp(0.05, 0.45) - 0.05) / 0.40).clamp(0.0, 1.0);
    let (a, n, r) = (f.along, f.dorsal, f.radial);
    let w = f.wrist;
    let out = std::cell::RefCell::new(Vec::<Tissue>::new());
    let tied = |pt: Vec3, joint: usize| Tied { rest: pt, joint };
    let chain = |name: &'static str, kind: TissueKind, group: TissueGroup, pts: &[(Vec3, usize, f32)], cover: f32| {
        out.borrow_mut().push(Tissue {
            name,
            kind,
            group,
            shape: Shape::Chain { points: pts.iter().map(|&(pt, j, _)| tied(pt, j)).collect(), radii: pts.iter().map(|&(_, _, rr)| rr).collect() },
            cover,
            activation: 0.0,
        });
    };
    let blob = |name: &'static str, kind: TissueKind, group: TissueGroup, c: Vec3, j: usize, rot: Quat, rad: Vec3, cover: f32| {
        out.borrow_mut().push(Tissue { name, kind, group, shape: Shape::Ellipsoid { center: tied(c, j), rotation: rot, radii: rad }, cover, activation: 0.0 });
    };
    // A point on the hand's mid plane, `al` along and `rd` toward the thumb.
    let plane = |al: f32, rd: f32| w + a * (al * sc) + r * (rd * sc);
    // Under the back (+1) or palm (-1) skin at a mid-plane point.
    let back = |q: Vec3, depth: f32| glove.under(q, n, depth);
    let palm = |q: Vec3, depth: f32| glove.under(q, -n, depth);
    let jp = |j: usize| joints[j];
    let (wj, fa) = (hj.wrist, hj.forearm);
    let body = TissueGroup::Body;
    let mcp = |i: usize| jp(hj.fingers[i][0]);

    // --- Forearm ends: radius and ulna ----------------------------------------
    let ulna_dir = (n * 0.55 - r * 0.85).normalize();
    blob("head of ulna (styloid)", TissueKind::Bone, body, glove.under(w - a * (0.012 * sc) - r * (0.006 * sc), ulna_dir, (0.0062 * sc) + thin), fa, Quat::IDENTITY, Vec3::splat(0.0062 * sc), thin);
    let rad_dir = (r * 0.9 + n * 0.2).normalize();
    chain("distal radius and radial styloid", TissueKind::Bone, body, &[
        (glove.under(w - a * (0.045 * sc) + r * (0.004 * sc), rad_dir, 0.009 * sc + thin + 0.002), fa, 0.009 * sc),
        (glove.under(w - a * (0.006 * sc) + r * (0.006 * sc), rad_dir, 0.0065 * sc + thin), fa, 0.0065 * sc),
    ], thin);
    // Wrist flexor tendons (palmaris longus, flexor carpi radialis) on the
    // inside of the wrist.
    for (k, rd) in [(0usize, 0.002_f32), (1, 0.010)] {
        let rr = [0.0018, 0.0022][k] * sc;
        chain(["palmaris longus tendon", "flexor carpi radialis tendon"][k], TissueKind::Tendon, body, &[
            (palm(plane(-0.065, rd), rr + thin + 0.002), fa, rr),
            (palm(plane(-0.030, rd), rr + thin + 0.0008), fa, rr),
            (palm(plane(0.004, rd * 0.7), rr + thin + 0.0025), wj, rr),
        ], thin);
    }

    // --- Metacarpals and knuckles ------------------------------------------------
    let head_r = [0.0072, 0.0076, 0.0078, 0.0070, 0.0064];
    for i in 1..5 {
        let head = mcp(i);
        let j = if i >= 3 { hj.pinky_base } else { wj };
        let base = w + (head - w) * 0.22 + n * (0.004 * sc);
        let hr = head_r[i] * sc;
        // Knuckle: the head under the skin over the joint (rounded, and
        // prominent once the finger bends away from it).
        let kn = back(head - a * (0.002 * sc), hr + thin * 0.8);
        let shaft = back(base.lerp(head, 0.55), 0.0042 * sc + thin + 0.0016);
        chain(["", "second metacarpal", "third metacarpal", "fourth metacarpal", "fifth metacarpal"][i], TissueKind::Bone, body, &[
            (back(base, 0.0055 * sc + thin + 0.0025), j, 0.0055 * sc),
            (shaft, j, 0.0042 * sc),
            (kn, j, hr),
        ], thin);
    }
    // Thumb metacarpal (CMC to MCP) and its head.
    let (t1, t2) = (jp(hj.fingers[0][0]), jp(hj.fingers[0][1]));
    let tdir = (t2 - t1).normalize();
    // GUESS: the thumbnail faces between the back of the hand and the thumb side.
    let t_back = (n * 0.55 + r * 0.45).reject_from(tdir).normalize();
    chain("first metacarpal", TissueKind::Bone, body, &[
        (glove.under(t1.lerp(t2, 0.15), t_back, 0.0068 * sc + thin + 0.002), hj.fingers[0][0], 0.0068 * sc),
        (glove.under(t1.lerp(t2, 0.92), t_back, head_r[0] * sc + thin * 0.8), hj.fingers[0][0], head_r[0] * sc),
    ], thin);

    // --- Muscles of the hand -------------------------------------------------------
    // First dorsal interosseous: fills the web between thumb and index.
    let i_base = w + (mcp(1) - w) * 0.25;
    let web = t1.lerp(i_base, 0.5).lerp(mcp(1), 0.25);
    let fdi_dir = (n * 0.7 + r * 0.7).normalize();
    chain("first dorsal interosseous", TissueKind::Muscle, body, &[
        (glove.under(t1.lerp(i_base, 0.55), fdi_dir, 0.007 * sc * m + thin + 0.001), wj, 0.007 * sc * m),
        (glove.under(web, fdi_dir, 0.0105 * sc * m + thin), wj, 0.0105 * sc * m),
        (glove.under(mcp(1) - a * (0.012 * sc) + r * (0.004 * sc), fdi_dir, 0.0055 * sc * m + thin), wj, 0.0055 * sc * m),
    ], thin);
    // Thenar eminence: the ball of the thumb on the palm.
    let th_c = glove.under(t1.lerp(t2, 0.45) - r * (0.010 * sc), -(n * 0.8 + r * 0.25).normalize(), 0.011 * sc * m + 0.0025);
    blob("thenar muscles", TissueKind::Muscle, body, th_c, hj.fingers[0][0], rot_from(tdir, -n), Vec3::new(0.021, 0.011, 0.014) * (sc * m), 0.0025 + thin * 0.5);
    // Hypothenar along the little-finger edge of the palm.
    let hy_dir = -(n * 0.75 + r * 0.6).normalize();
    chain("hypothenar muscles", TissueKind::Muscle, body, &[
        (glove.under(plane(0.022, -0.018), hy_dir, 0.009 * sc * m + 0.003), wj, 0.0085 * sc * m),
        (glove.under(plane(0.050, -0.024), hy_dir, 0.0095 * sc * m + 0.003), hj.pinky_base, 0.0095 * sc * m),
        (glove.under(mcp(4) - a * (0.014 * sc), hy_dir, 0.006 * sc * m + 0.003), hj.pinky_base, 0.006 * sc * m),
    ], 0.003 + thin * 0.5);
    // Pad across the palm under the knuckles (where calluses form).
    let line = mcp(1) - mcp(4);
    let pp_c = palm(mcp(1).lerp(mcp(4), 0.5) - a * (0.006 * sc), 0.0055 * pad * sc);
    blob("distal palmar pad", TissueKind::Fat, body, pp_c, wj, rot_from(line, -n), Vec3::new(line.length() * 0.55, 0.0055 * pad * sc, 0.009 * sc), 0.0);

    // --- Extensor tendons ------------------------------------------------------------
    // Extensor digitorum: under the retinaculum at the wrist (deep), fanning
    // out over the back of the hand to each knuckle, then over the finger
    // (as the extensor hood, in the finger's own group).
    let ted = |k: usize| 0.0019 * sc * if k == 1 { 1.05 } else { 1.0 };
    for i in 1..5 {
        let rr = ted(i);
        let fan = [0.0, 0.004, 0.0, -0.004, -0.008][i];
        let head = mcp(i);
        let mid = w.lerp(head, 0.55);
        let jm = hj.fingers[i][0];
        chain("extensor digitorum tendon", TissueKind::Tendon, body, &[
            (back(plane(-0.055, fan * 0.6), rr + thin + 0.0025), fa, rr),
            (back(plane(-0.002, fan), rr + thin + 0.0026), wj, rr),
            (back(mid, rr + thin + 0.0004), wj, rr),
            (back(head - a * (0.008 * sc), rr + thin * 0.6), wj, rr * 0.95),
        ], thin * 0.6);
        let (p1, p2) = (jp(hj.fingers[i][0]), jp(hj.fingers[i][1]));
        chain("extensor hood", TissueKind::Tendon, TissueGroup::Digit(i as u8), &[
            (back(head + a * (0.002 * sc), rr + thin * 0.4), jm, rr * 1.15),
            (back(p1.lerp(p2, 0.55), rr * 1.2 + 0.0006), jm, rr * 1.3),
            (back(p2 - (p2 - p1).normalize() * (0.003 * sc), rr + 0.0006), jm, rr),
        ], 0.0004);
    }
    // Thumb: extensor pollicis longus (from the middle of the wrist) and
    // brevis (from the thumb side); the hollow between them is the
    // anatomical snuffbox.
    let t3 = jp(hj.fingers[0][2]);
    let epl_r = 0.0021 * sc;
    chain("extensor pollicis longus tendon", TissueKind::Tendon, body, &[
        (back(plane(-0.050, 0.010), epl_r + thin + 0.0028), fa, epl_r),
        (back(plane(-0.004, 0.012), epl_r + thin + 0.0022), wj, epl_r),
        (glove.under(t1.lerp(t2, 0.35), t_back, epl_r + thin * 0.5), hj.fingers[0][0], epl_r),
        (glove.under(t2 - tdir * (0.004 * sc), t_back, epl_r + thin * 0.4), hj.fingers[0][0], epl_r),
    ], thin * 0.5);
    let epb_dir = (r * 0.85 + n * 0.25).normalize();
    chain("extensor pollicis brevis and abductor pollicis longus tendons", TissueKind::Tendon, body, &[
        (glove.under(plane(-0.050, 0.020), epb_dir, 0.0026 * sc + thin + 0.002), fa, 0.0026 * sc),
        (glove.under(plane(-0.004, 0.020), epb_dir, 0.0024 * sc + thin + 0.0012), wj, 0.0024 * sc),
        (glove.under(t1.lerp(t2, 0.40), (t_back * 0.4 + epb_dir * 0.6).normalize(), 0.0020 * sc + thin * 0.5), hj.fingers[0][0], 0.0020 * sc),
    ], thin * 0.5);
    chain("extensor pollicis longus tendon (thumb)", TissueKind::Tendon, TissueGroup::Digit(0), &[
        (glove.under(t2 + tdir * (0.002 * sc), t_back, epl_r + 0.0005), hj.fingers[0][1], epl_r * 1.1),
        (glove.under(t2.lerp(t3, 0.85), t_back, epl_r + 0.0005), hj.fingers[0][1], epl_r),
    ], 0.0004);

    // --- Veins on the back of the hand --------------------------------------------
    // GUESS: a typical dorsal venous arch draining into the cephalic vein
    // (thumb side) and the basilic vein (little-finger side); real people
    // vary a lot. Leaner and more muscular hands show them more.
    let vr = (0.0010 + 0.0008 * lean) * sc * m.sqrt();
    let vd = |q: Vec3| back(q, vr + 0.00035 + (1.0 - lean) * 0.0012);
    let vein = |name: &'static str, pts: &[(f32, f32, usize)]| {
        let v: Vec<(Vec3, usize, f32)> = pts.iter().map(|&(al, rd, j)| (vd(plane(al, rd)), j, vr)).collect();
        chain(name, TissueKind::Vein, body, &v, 0.0002);
    };
    vein("dorsal venous arch", &[(0.050, -0.026, wj), (0.062, -0.012, wj), (0.066, 0.002, wj), (0.058, 0.016, wj), (0.040, 0.024, wj)]);
    vein("cephalic vein", &[(0.040, 0.024, wj), (0.012, 0.024, wj), (-0.020, 0.020, fa), (-0.062, 0.016, fa)]);
    vein("basilic vein", &[(0.050, -0.026, wj), (0.020, -0.024, wj), (-0.015, -0.020, fa), (-0.062, -0.016, fa)]);
    vein("dorsal metacarpal vein", &[(0.084, -0.008, wj), (0.066, 0.002, wj)]);
    vein("dorsal metacarpal vein", &[(0.080, 0.010, wj), (0.058, 0.016, wj)]);

    // --- Fingers: soft tissue, knuckle bumps, pads, nails ------------------------------
    for i in 0..5 {
        let g = TissueGroup::Digit(i as u8);
        let js = hj.fingers[i];
        let pts: Vec<Vec3> = js.iter().map(|&j| jp(j)).collect();
        // The thumb's digit starts at its MCP (its metacarpal is in the palm).
        let first = usize::from(i == 0);
        let seg_dir = |s: usize| (pts[s + 1] - pts[s]).normalize();
        // The finger's own back direction: out of its curl plane's convex
        // side (fingers roll a little relative to the hand); the hand's back
        // direction when the finger is too straight to tell.
        let hint = if i == 0 { t_back } else { n };
        let curl_axis = (pts[1] - pts[0]).cross(pts[3] - pts[1]);
        let fback = |s: usize| {
            let sd = seg_dir(s);
            let own = if curl_axis.length() > 2e-4 { curl_axis.normalize().cross(sd) } else { hint };
            let own = if own.dot(hint) < 0.0 { -own } else { own };
            // GUESS: trust the curl plane 70%, the hand's direction 30%.
            (own * 0.7 + hint * 0.3).reject_from(sd).normalize()
        };
        // Fingertip on the skin.
        let last = 2;
        let tip_skin = glove.exit(pts[2].lerp(pts[3], 0.5), seg_dir(last)).unwrap_or(pts[3]);
        let tip_c = tip_skin - seg_dir(last) * (radii[i][2] * 0.95);
        // Soft tissue core (phalanges, flexor sheath, fat) a little inside
        // the learned finger, so the knuckles, pads and nail shape it.
        let mut core = Vec::new();
        for s in first..3 {
            core.push((pts[s], js[s], radii[i][s] * 0.86));
        }
        core.push((tip_c, js[2], radii[i][2] * 0.86));
        chain(FINGERS[i], TissueKind::Muscle, g, &core, 0.0);
        // Knuckle bumps over the middle and end joints (heads of the
        // proximal and middle phalanges).
        for s in [1usize, 2] {
            if i == 0 && s == 2 {
                continue;
            }
            let rr = radii[i][s - 1];
            let k = if s == 1 { 1.0 } else { 0.8 };
            let c = glove.under(pts[s] - seg_dir(s - 1) * (rr * 0.25), fback(s - 1), rr * 0.42 * k + thin * 0.45);
            blob("finger knuckle", TissueKind::Bone, g, c, js[s - 1], rot_from(seg_dir(s - 1), fback(s - 1)), Vec3::new(0.62, 0.42, 0.62) * (rr * k), thin * 0.45);
        }
        // Pads on the palm side of each segment; the creases fall between them.
        for s in first..3 {
            let (pa, pb) = (pts[s], if s == 2 { tip_c } else { pts[s + 1] });
            let rr = radii[i][s];
            let len = (pb - pa).length();
            let c = glove.under(pa.lerp(pb, 0.52), -fback(s), rr * 0.48 + 0.0004);
            blob("finger pad", TissueKind::Fat, g, c, js[s], rot_from(seg_dir(s), fback(s)), Vec3::new(len * 0.36, rr * 0.50 * pad.sqrt(), rr * 0.72), 0.0);
        }
        // Fingertip pulp.
        let rt = radii[i][2];
        let pulp = glove.under(pts[2].lerp(tip_skin, 0.70), -fback(2), rt * 0.62);
        blob("fingertip pulp", TissueKind::Fat, g, pulp, js[2], rot_from(seg_dir(2), fback(2)), Vec3::new(0.85, 0.60, 0.80) * (rt * pad.sqrt()), 0.0);
        // Nail over the last phalanx: from the nail fold to the free edge.
        let nb = glove.exit(pts[2].lerp(tip_skin, 0.36), fback(2)).unwrap_or(pts[2]);
        let nt = glove.exit(pts[2].lerp(tip_skin, 0.93), fback(2)).unwrap_or(tip_skin) + seg_dir(2) * (0.0012 * sc);
        out.borrow_mut().push(Tissue {
            name: if i == 0 { "thumbnail" } else { "fingernail" },
            kind: TissueKind::Nail,
            group: g,
            shape: Shape::Nail {
                base: tied(nb + fback(2) * 0.0001, js[2]),
                tip: tied(nt + fback(2) * 0.0002, js[2]),
                up: fback(2),
                half_width: rt * if i == 0 { 0.74 } else { 0.68 },
                thickness: 0.0008 * sc,
                curve: rt * 0.95,
            },
            cover: 0.0,
            activation: 0.0,
        });
    }
    out.into_inner()
}
