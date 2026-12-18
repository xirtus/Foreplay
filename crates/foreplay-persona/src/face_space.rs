// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona faces on the learned shape space: head identity, a relaxed
//! expression, real eyes, lashes, brows and per-vertex face regions.
//!
//! The finest MHR mesh (lod0, 73,639 vertices, Apache-2.0 data converted by
//! `scripts/persona/fetch_mhr.sh lod0`) closes each eye opening with a few
//! large flat triangles: a blank "statue" eye. That, more than anything,
//! made Persona faces look dead. [`FaceRig`] finds those triangles once on
//! the mean mesh (fixed topology, so the result holds for every identity),
//! and for any evaluated identity builds:
//!
//! * an eyeball surface that fills the lid opening exactly (the opening's
//!   triangles subdivided and pushed onto a fitted 12 mm globe, so there is
//!   never a gap or a poke-through at the lid margin), with the iris and
//!   pupil placed on the gaze axis;
//! * lashes rooted along the upper and lower lid margins;
//! * brow hairs rooted on the skin in an anatomical brow band;
//! * per-vertex region weights (lips, lids, nose, cheeks, forehead, beard
//!   area, ears) that drive [`crate::face_detail`].
//!
//! Head identity uses MHR's 20 learned head components; the expression
//! block (72 shapes learned from scans) gives soft lids and a slight smile.
//! Everything here is our code; the data file is generated, never shipped
//! in git. MetaHuman stays a visual reference only.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use bevy_math::Vec3;

use crate::shape_space::{PersonaShapeSpace, ShapeBlockKind};

/// Number of learned head identity components.
pub const HEAD_COMPONENTS: usize = 20;

/// Expression shape index (within the expression block) that closes the left lids.
pub const EXPR_BLINK_LEFT: usize = 14;
/// Expression shape index that closes the right lids.
pub const EXPR_BLINK_RIGHT: usize = 15;
/// Expression shape indices that pull the left / right mouth corner up and
/// out (zygomaticus major, the smile muscle; MHR shapes 77 and 78).
pub const EXPR_SMILE: [usize; 2] = [32, 33];
/// Expression shape indices with a softer corner lift and cheek fullness (MHR 55, 56).
pub const EXPR_SMILE_SOFT: [usize; 2] = [10, 11];

/// Errors building a [`FaceRig`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FaceRigError {
    /// The shape space has no head identity or expression block (needs a version 3 lod0 file).
    #[error("shape space has no face blocks; build it with fetch_mhr.sh lod0")]
    NoFaceBlocks,
    /// The eye openings were not found on the mean mesh.
    #[error("eye openings not found on the mean mesh")]
    NoEyes,
}

/// Iris colours (melanin in the anterior stroma, Rayleigh-blue stroma when light).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrisColour {
    /// Dark brown.
    Brown,
    /// Brown-green with a gold collarette.
    Hazel,
    /// Green with amber near the pupil.
    Green,
    /// Grey-blue.
    Blue,
}

/// Everything that makes one face, on top of a body.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceParams {
    /// Head identity weights (about unit variance each).
    pub head: [f32; HEAD_COMPONENTS],
    /// 0 relaxed .. 1 full closed smile.
    pub smile: f32,
    /// Upper lid rest, 0 wide open .. 1 closed; 0.12 is a relaxed, unstaring look.
    pub lid_rest: f32,
    /// Age in years (18+); drives fine lines and wrinkle depth.
    pub age_years: f32,
    /// 0 female .. 1 male (beard shadow, brow weight, pore size).
    pub sex_spectrum: f32,
    /// Epidermal melanin 0 (very fair) .. 1 (very dark).
    pub melanin: f32,
    /// Iris colour.
    pub iris: IrisColour,
    /// Brow and lash hair colour, linear RGB.
    pub hair_colour: Vec3,
    /// Seed for hair placement and skin noise.
    pub seed: u32,
}

impl Default for FaceParams {
    fn default() -> Self {
        Self {
            head: [0.0; HEAD_COMPONENTS],
            smile: 0.35,
            lid_rest: 0.2,
            age_years: 28.0,
            sex_spectrum: 0.5,
            melanin: 0.25,
            iris: IrisColour::Hazel,
            hair_colour: Vec3::new(0.03, 0.018, 0.011),
            seed: 7,
        }
    }
}

/// Per-vertex face region weights in 0..1.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FaceRegions {
    /// Lip vermilion (red part).
    pub lips: Vec<f32>,
    /// Upper and lower eyelid skin.
    pub lids: Vec<f32>,
    /// Nose.
    pub nose: Vec<f32>,
    /// Cheeks (malar fat pads).
    pub cheeks: Vec<f32>,
    /// Forehead.
    pub forehead: Vec<f32>,
    /// Beard-shadow area (upper lip, chin, jaw), not the lips.
    pub beard: Vec<f32>,
    /// Ears.
    pub ears: Vec<f32>,
    /// Anywhere on the face (front of the head), for pores and fine lines.
    pub face: Vec<f32>,
}

/// One eye opening as found on the mean mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct EyeOpening {
    /// +1 for the character's left eye (+x), -1 for the right.
    pub side: f32,
    /// Triangles that close the opening on the source mesh (hidden when rendering).
    pub faces: Vec<[u32; 3]>,
    /// Lid-margin vertices along the upper lid, inner corner to outer corner.
    pub upper: Vec<u32>,
    /// Lid-margin vertices along the lower lid, inner corner to outer corner.
    pub lower: Vec<u32>,
}

/// An eye evaluated for one identity (metres).
#[derive(Debug, Clone, PartialEq)]
pub struct EyeGlobe {
    /// +1 left, -1 right.
    pub side: f32,
    /// Globe centre.
    pub centre: Vec3,
    /// Globe radius (about 12 mm).
    pub radius: f32,
    /// Unit gaze direction.
    pub gaze: Vec3,
    /// Iris (limbus) radius on the globe surface, metres.
    pub iris_radius: f32,
    /// Pupil radius, metres.
    pub pupil_radius: f32,
    /// Eyeball surface filling the opening: positions.
    pub positions: Vec<Vec3>,
    /// Triangle list into `positions`.
    pub indices: Vec<u32>,
    /// Upper lid margin polyline (for the lid shadow on the eye and lash roots).
    pub upper_margin: Vec<Vec3>,
    /// Lower lid margin polyline.
    pub lower_margin: Vec<Vec3>,
}

/// A hair strand (lash or brow) as a polyline in metres.
#[derive(Debug, Clone, PartialEq)]
pub struct HairStrand {
    /// Root to tip.
    pub points: Vec<Vec3>,
    /// Width at the root, metres.
    pub root_width: f32,
    /// Width at the tip, metres.
    pub tip_width: f32,
}

/// A brow hair root on the skin, as a triangle and barycentric weights,
/// with its lie direction in the mean mesh (so it follows any identity).
#[derive(Debug, Clone, Copy, PartialEq)]
struct BrowRoot {
    tri: [u32; 3],
    bary: [f32; 3],
    along: f32,
    length: f32,
    rand: f32,
}

/// The face rig: what was found once on the mean mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceRig {
    /// Left and right eye openings.
    pub eyes: [EyeOpening; 2],
    /// Region weights per vertex.
    pub regions: FaceRegions,
    /// Source mesh triangles with the eye-closing triangles removed.
    pub skin_faces: Vec<[u32; 3]>,
    brow_roots: [Vec<BrowRoot>; 2],
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn rand01(seed: u32, i: u32) -> f32 {
    (hash(seed ^ hash(i.wrapping_mul(0x9e37_79b9))) >> 8) as f32 / (1u32 << 24) as f32
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn tri_area(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b - a).cross(c - a).length() * 0.5
}

/// Vertex normals (area weighted) for a triangle list.
#[must_use]
pub fn vertex_normals(p: &[Vec3], faces: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for f in faces {
        let (a, b, c) = (f[0] as usize, f[1] as usize, f[2] as usize);
        let fnrm = (p[b] - p[a]).cross(p[c] - p[a]);
        n[a] += fnrm;
        n[b] += fnrm;
        n[c] += fnrm;
    }
    n.into_iter().map(|x| x.normalize_or(Vec3::Y)).collect()
}

/// Finds one eye opening: the connected set of large triangles inside the
/// lid aperture near `centre_cm` on the mean mesh (in centimetres).
fn find_opening(rest_cm: &[Vec3], faces: &[[u32; 3]], side: f32) -> Option<EyeOpening> {
    let centre = Vec3::new(3.3 * side, 162.2, 12.0);
    let mut cand: Vec<usize> = Vec::new();
    for (i, f) in faces.iter().enumerate() {
        let (a, b, c) = (
            rest_cm[f[0] as usize],
            rest_cm[f[1] as usize],
            rest_cm[f[2] as usize],
        );
        let m = (a + b + c) / 3.0;
        if (m.x - centre.x).abs() < 1.8
            && (m.y - centre.y).abs() < 0.8
            && m.z > 10.0
            && tri_area(a, b, c) > 0.008
        {
            cand.push(i);
        }
    }
    let seed = *cand.iter().max_by(|&&i, &&j| {
        let ai = tri_area(
            rest_cm[faces[i][0] as usize],
            rest_cm[faces[i][1] as usize],
            rest_cm[faces[i][2] as usize],
        );
        let aj = tri_area(
            rest_cm[faces[j][0] as usize],
            rest_cm[faces[j][1] as usize],
            rest_cm[faces[j][2] as usize],
        );
        ai.total_cmp(&aj)
    })?;
    // Connected component of candidate faces through shared edges.
    let set: std::collections::HashSet<usize> = cand.iter().copied().collect();
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for &i in &cand {
        let f = faces[i];
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            edge_faces.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let mut seen = std::collections::HashSet::from([seed]);
    let mut stack = vec![seed];
    while let Some(i) = stack.pop() {
        let f = faces[i];
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            for &j in &edge_faces[&(a.min(b), a.max(b))] {
                if set.contains(&j) && seen.insert(j) {
                    stack.push(j);
                }
            }
        }
    }
    let mut chosen: Vec<usize> = seen.into_iter().collect();
    chosen.sort_unstable();
    let ofaces: Vec<[u32; 3]> = chosen.iter().map(|&i| faces[i]).collect();
    // Boundary loop: edges used once within the opening.
    let mut count: HashMap<(u32, u32), u32> = HashMap::new();
    for f in &ofaces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            *count.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(a, b), &c) in &count {
        if c == 1 {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    // Walk the loop from the inner corner (smallest |x|).
    let start = *adj.keys().min_by(|&&a, &&b| {
        rest_cm[a as usize]
            .x
            .abs()
            .total_cmp(&rest_cm[b as usize].x.abs())
    })?;
    let mut ring = vec![start];
    let mut prev = u32::MAX;
    let mut cur = start;
    loop {
        let next = adj[&cur]
            .iter()
            .copied()
            .find(|&n| n != prev && (ring.len() < 2 || n != ring[ring.len() - 2]));
        let Some(next) = next else { break };
        if next == start || ring.len() > adj.len() {
            break;
        }
        ring.push(next);
        prev = cur;
        cur = next;
    }
    if ring.len() < 8 {
        return None;
    }
    let outer = (0..ring.len()).max_by(|&i, &j| {
        rest_cm[ring[i] as usize]
            .x
            .abs()
            .total_cmp(&rest_cm[ring[j] as usize].x.abs())
    })?;
    let a: Vec<u32> = ring[..=outer].to_vec();
    let mut b: Vec<u32> = ring[outer..].to_vec();
    b.push(start);
    b.reverse();
    let mean_y = |v: &[u32]| v.iter().map(|&i| rest_cm[i as usize].y).sum::<f32>() / v.len() as f32;
    let (upper, lower) = if mean_y(&a) > mean_y(&b) {
        (a, b)
    } else {
        (b, a)
    };
    Some(EyeOpening {
        side,
        faces: ofaces,
        upper,
        lower,
    })
}

/// Lip vermilion weight at a mean-mesh point (centimetres, MHR lod0 layout).
fn lip_weight(p: Vec3) -> f32 {
    let ax = p.x.abs();
    let half = 2.45;
    if ax > half + 0.1 || p.z < 11.0 {
        return 0.0;
    }
    let u = (ax / half).min(1.0);
    let seam = 155.77 - 0.29 * u * u;
    let taper = (1.0 - u * u).max(0.0);
    // Cupid's bow: peaks at |x| ~ 0.5 cm, a dip in the middle.
    let bow = 0.08 * (-((ax - 0.5) / 0.28).powi(2)).exp() - 0.05 * (-(ax / 0.22).powi(2)).exp();
    let up = 0.62 * taper.powf(0.65) + bow;
    let low = 0.92 * taper.powf(0.55);
    let soft = 0.07;
    let d = p.y - seam;
    let inside_up = smoothstep(up + soft, up - soft, d) * smoothstep(-0.05, 0.0, d + 0.05);
    let inside_low = smoothstep(-low - soft, -low + soft, d) * smoothstep(0.05, 0.0, d - 0.05);
    let corner = smoothstep(half + 0.1, half - 0.25, ax);
    // The slit going into the mouth counts as lip too.
    let slit = if d.abs() < 0.12 && p.z < 13.9 {
        1.0
    } else {
        0.0
    };
    (inside_up.max(inside_low).max(slit) * corner).clamp(0.0, 1.0)
}

fn blob(p: Vec3, c: Vec3, r: Vec3) -> f32 {
    let q = (p - c) / r;
    (-q.length_squared()).exp()
}

fn regions_for(rest_cm: &[Vec3], eyes: &[EyeOpening; 2]) -> FaceRegions {
    let n = rest_cm.len();
    let mut r = FaceRegions {
        lips: vec![0.0; n],
        lids: vec![0.0; n],
        nose: vec![0.0; n],
        cheeks: vec![0.0; n],
        forehead: vec![0.0; n],
        beard: vec![0.0; n],
        ears: vec![0.0; n],
        face: vec![0.0; n],
    };
    let eye_c: Vec<Vec3> = eyes
        .iter()
        .map(|e| {
            let all: Vec<Vec3> = e
                .upper
                .iter()
                .chain(&e.lower)
                .map(|&i| rest_cm[i as usize])
                .collect();
            all.iter().copied().sum::<Vec3>() / all.len() as f32
        })
        .collect();
    for (i, &p) in rest_cm.iter().enumerate() {
        if p.y < 140.0 {
            continue;
        }
        let ax = p.x.abs();
        let front = smoothstep(4.0, 9.0, p.z)
            * smoothstep(170.5, 167.5, p.y)
            * smoothstep(147.0, 150.5, p.y);
        r.face[i] = front;
        r.lips[i] = lip_weight(p);
        let mut lid: f32 = 0.0;
        for c in &eye_c {
            let q = Vec3::new((p.x - c.x) / 1.75, (p.y - c.y) / 1.05, 0.0);
            lid = lid.max(smoothstep(1.0, 0.6, q.length()) * smoothstep(9.0, 10.5, p.z));
        }
        r.lids[i] = lid;
        r.nose[i] = (blob(p, Vec3::new(0.0, 158.6, 14.6), Vec3::new(1.3, 2.4, 2.2))
            * smoothstep(1.6, 0.6, ax))
        .min(1.0);
        r.cheeks[i] = blob(
            Vec3::new(ax, p.y, p.z),
            Vec3::new(4.1, 158.2, 11.0),
            Vec3::new(1.9, 1.7, 2.5),
        );
        r.forehead[i] = smoothstep(164.2, 165.4, p.y)
            * smoothstep(170.0, 168.0, p.y)
            * smoothstep(6.5, 4.5, ax)
            * smoothstep(7.0, 10.0, p.z);
        let lower_face = smoothstep(157.3, 156.6, p.y) * smoothstep(148.0, 150.0, p.y);
        r.beard[i] =
            (lower_face * smoothstep(5.5, 3.0, p.z.min(14.0) - 8.0 + (6.0 - ax).max(0.0)) * front)
                .max(lower_face * smoothstep(7.0, 5.0, ax) * front)
                * (1.0 - r.lips[i]);
        r.ears[i] = smoothstep(5.6, 6.6, ax)
            * smoothstep(154.5, 156.0, p.y)
            * smoothstep(166.0, 164.5, p.y)
            * smoothstep(2.5, 5.0, p.z)
                .max(0.0)
                .min(1.0)
                .max(smoothstep(8.0, 5.0, p.z));
    }
    r
}

/// Brow band in mean-mesh centimetres: lower and upper edge at parameter `t`
/// (0 inner head .. 1 tail) for the side with sign `s`.
fn brow_band(t: f32, eye_inner_x: f32, eye_outer_x: f32, eye_top_y: f32) -> (f32, f32, f32) {
    let x = eye_inner_x - 0.25 + t * (eye_outer_x - eye_inner_x + 0.65);
    // Arch peaks two thirds out; the head is lowest and thickest.
    let arch = (std::f32::consts::PI * (t / 0.66).min(1.0) * 0.5).sin() * 0.55
        - smoothstep(0.66, 1.0, t) * 0.55;
    let centre = eye_top_y + 1.05 + arch;
    let thick = 0.78 * (1.0 - t) + 0.26 * t;
    (x, centre - thick * 0.45, centre + thick * 0.55)
}

impl FaceRig {
    /// Finds the eye openings, regions and brow roots on the mean mesh.
    ///
    /// # Errors
    /// [`FaceRigError::NoFaceBlocks`] if the file has no head/expression
    /// blocks, [`FaceRigError::NoEyes`] if the openings are not found.
    pub fn new(space: &PersonaShapeSpace, seed: u32) -> Result<Self, FaceRigError> {
        if space.block(ShapeBlockKind::HeadIdentity).is_none() {
            return Err(FaceRigError::NoFaceBlocks);
        }
        let rest_cm: Vec<Vec3> = space.mean.iter().map(|p| *p * 100.0).collect();
        let left = find_opening(&rest_cm, &space.faces, 1.0).ok_or(FaceRigError::NoEyes)?;
        let right = find_opening(&rest_cm, &space.faces, -1.0).ok_or(FaceRigError::NoEyes)?;
        let hidden: std::collections::HashSet<[u32; 3]> =
            left.faces.iter().chain(&right.faces).copied().collect();
        let skin_faces = space
            .faces
            .iter()
            .copied()
            .filter(|f| !hidden.contains(f))
            .collect();
        let eyes = [left, right];
        let regions = regions_for(&rest_cm, &eyes);
        let brow_roots = [0, 1].map(|k| {
            brow_roots(
                &rest_cm,
                &space.faces,
                &eyes[k],
                seed.wrapping_add(k as u32 * 7919),
            )
        });
        Ok(Self {
            eyes,
            regions,
            skin_faces,
            brow_roots,
        })
    }

    /// Body + head + expression positions for `params` (metres, feet on y = 0).
    #[must_use]
    pub fn evaluate(
        &self,
        space: &PersonaShapeSpace,
        body: &[f32],
        params: &FaceParams,
        height_m: f32,
    ) -> Vec<Vec3> {
        let mut expr = vec![0.0_f32; 72];
        let sm = params.smile.clamp(0.0, 1.0);
        for i in EXPR_SMILE {
            expr[i] = sm;
        }
        for i in EXPR_SMILE_SOFT {
            expr[i] = sm * 0.4;
        }
        expr[EXPR_BLINK_LEFT] = params.lid_rest.clamp(0.0, 1.0);
        expr[EXPR_BLINK_RIGHT] = params.lid_rest.clamp(0.0, 1.0);
        space.evaluate_with_face(body, &params.head, &expr, height_m)
    }

    /// Builds both eyeballs for evaluated positions. `look_at` is the point the eyes converge on.
    #[must_use]
    pub fn eyes(&self, positions: &[Vec3], look_at: Vec3) -> [EyeGlobe; 2] {
        // Scale from the inter-canthal span relative to the mean (~3.2 cm per opening).
        [0, 1].map(|k| build_globe(&self.eyes[k], positions, look_at))
    }

    /// Lashes along both lid margins.
    #[must_use]
    pub fn lashes(
        &self,
        _positions: &[Vec3],
        normals: &[Vec3],
        eyes: &[EyeGlobe; 2],
        seed: u32,
    ) -> Vec<HairStrand> {
        let mut out = Vec::new();
        for (k, eye) in eyes.iter().enumerate() {
            for (upper, count, len) in [(true, 120usize, 0.0105_f32), (false, 60usize, 0.0055_f32)]
            {
                let margin = if upper {
                    &eye.upper_margin
                } else {
                    &eye.lower_margin
                };
                let ids = if upper {
                    &self.eyes[k].upper
                } else {
                    &self.eyes[k].lower
                };
                let cum = cumulative(margin);
                let total = *cum.last().unwrap_or(&0.0);
                for j in 0..count {
                    let r = rand01(seed ^ (k as u32 * 131 + upper as u32 * 17), j as u32);
                    let t = ((j as f32 + 0.5 + (r - 0.5) * 0.8) / count as f32).clamp(0.0, 1.0);
                    // No lashes on the inner sixth (caruncle) and sparse at the outer end.
                    if t < 0.16 {
                        continue;
                    }
                    let (root, seg) = sample_polyline(margin, &cum, t * total);
                    let nrm = (normals[ids[seg] as usize] * 0.5
                        + normals[ids[(seg + 1).min(ids.len() - 1)] as usize] * 0.5)
                        .normalize_or(Vec3::Z);
                    let away = (root - eye.centre).normalize_or(Vec3::Z);
                    let vert = if upper { Vec3::Y } else { -Vec3::Y };
                    // Longest in the middle-outer third.
                    let prof = (std::f32::consts::PI * ((t - 0.16) / 0.84).clamp(0.0, 1.0))
                        .sin()
                        .powf(0.6)
                        * 0.65
                        + 0.35;
                    let l = len
                        * prof
                        * (0.8
                            + 0.4
                                * rand01(
                                    seed ^ 0xabc,
                                    j as u32 + k as u32 * 1000 + upper as u32 * 500,
                                ));
                    let lateral = Vec3::X * eye.side * (t - 0.45) * 0.6;
                    let d0 = (away * 0.55 + nrm * 0.45 + vert * 0.15 + lateral * 0.3)
                        .normalize_or(Vec3::Z);
                    let curl = (vert * 1.0 + lateral * 0.4).normalize_or(vert);
                    let mut pts = Vec::with_capacity(7);
                    let mut p = root - away * 0.0004;
                    let mut d = d0;
                    for s in 0..7 {
                        pts.push(p);
                        let step = l / 6.0;
                        if s < 6 {
                            p += d * step;
                            d = (d + curl * (if upper { 0.38 } else { 0.22 })).normalize_or(d);
                        }
                    }
                    out.push(HairStrand {
                        points: pts,
                        root_width: 0.00016,
                        tip_width: 0.00003,
                    });
                }
            }
        }
        out
    }

    /// Brow hairs on the evaluated skin.
    #[must_use]
    pub fn brows(
        &self,
        positions: &[Vec3],
        normals: &[Vec3],
        params: &FaceParams,
        eyes: &[EyeGlobe; 2],
    ) -> Vec<HairStrand> {
        let mut out = Vec::new();
        let weight = 0.8 + 0.4 * params.sex_spectrum;
        for (k, roots) in self.brow_roots.iter().enumerate() {
            let side = eyes[k].side;
            for (j, r) in roots.iter().enumerate() {
                if r.rand > weight.min(1.0) * 0.98 + 0.02 && params.sex_spectrum < 0.5 {
                    continue;
                }
                let p = positions[r.tri[0] as usize] * r.bary[0]
                    + positions[r.tri[1] as usize] * r.bary[1]
                    + positions[r.tri[2] as usize] * r.bary[2];
                let n = (normals[r.tri[0] as usize] * r.bary[0]
                    + normals[r.tri[1] as usize] * r.bary[1]
                    + normals[r.tri[2] as usize] * r.bary[2])
                    .normalize_or(Vec3::Z);
                // Inner head hairs point up and a little out; the body and tail lie lateral and down.
                let t = r.along;
                let up = (1.0 - smoothstep(0.08, 0.35, t)) * 0.95 + 0.25
                    - smoothstep(0.6, 1.0, t) * 0.55;
                let jitter = (rand01(params.seed ^ 0x51, j as u32 + 9000 * k as u32) - 0.5) * 0.5;
                let dir_world = Vec3::new(side * (1.0 - up.abs() * 0.6), up + jitter * 0.4, 0.0);
                let tang = (dir_world - n * dir_world.dot(n)).normalize_or(Vec3::X * side);
                let lift = 0.22;
                let l = r.length * (0.85 + 0.3 * params.sex_spectrum);
                let mut pts = Vec::with_capacity(5);
                let mut q = p + n * 0.00005;
                let mut d = (tang + n * lift).normalize_or(tang);
                for s in 0..5 {
                    pts.push(q);
                    if s < 4 {
                        q += d * (l / 4.0);
                        // Lie back down onto the skin.
                        d = (d - n * 0.16).normalize_or(d);
                    }
                }
                out.push(HairStrand {
                    points: pts,
                    root_width: 0.00007 * (0.9 + 0.3 * params.sex_spectrum),
                    tip_width: 0.00002,
                });
            }
        }
        out
    }
}

fn cumulative(p: &[Vec3]) -> Vec<f32> {
    let mut c = vec![0.0];
    for w in p.windows(2) {
        c.push(c.last().copied().unwrap_or(0.0) + (w[1] - w[0]).length());
    }
    c
}

fn sample_polyline(p: &[Vec3], cum: &[f32], s: f32) -> (Vec3, usize) {
    for i in 0..p.len().saturating_sub(1) {
        if s <= cum[i + 1] || i + 2 == p.len() {
            let t = ((s - cum[i]) / (cum[i + 1] - cum[i]).max(1e-9)).clamp(0.0, 1.0);
            return (p[i].lerp(p[i + 1], t), i);
        }
    }
    (p[0], 0)
}

fn brow_roots(rest_cm: &[Vec3], faces: &[[u32; 3]], eye: &EyeOpening, seed: u32) -> Vec<BrowRoot> {
    let pts: Vec<Vec3> = eye
        .upper
        .iter()
        .chain(&eye.lower)
        .map(|&i| rest_cm[i as usize])
        .collect();
    let inner_x = pts.iter().map(|p| p.x.abs()).fold(f32::MAX, f32::min);
    let outer_x = pts.iter().map(|p| p.x.abs()).fold(0.0, f32::max);
    let top_y = eye
        .upper
        .iter()
        .map(|&i| rest_cm[i as usize].y)
        .fold(f32::MIN, f32::max);
    let s = eye.side;
    let mut out = Vec::new();
    let mut idx = 0u32;
    for f in faces {
        let (a, b, c) = (
            rest_cm[f[0] as usize],
            rest_cm[f[1] as usize],
            rest_cm[f[2] as usize],
        );
        let m = (a + b + c) / 3.0;
        if m.x * s < inner_x - 0.6
            || m.x * s > outer_x + 0.9
            || m.y < top_y
            || m.y > top_y + 3.0
            || m.z < 8.0
        {
            continue;
        }
        let area = tri_area(a, b, c);
        // ~ 130 hairs per cm^2 at the head of the brow.
        let expect = area * 260.0;
        let mut n = expect.floor() as u32;
        if rand01(seed, idx) < expect.fract() {
            n += 1;
        }
        idx += 1;
        for h in 0..n {
            let r1 = rand01(seed ^ 0x1234, idx * 64 + h);
            let r2 = rand01(seed ^ 0x8765, idx * 64 + h);
            let (u, v) = if r1 + r2 > 1.0 {
                (1.0 - r1, 1.0 - r2)
            } else {
                (r1, r2)
            };
            let bary = [1.0 - u - v, u, v];
            let p = a * bary[0] + b * bary[1] + c * bary[2];
            let t = ((p.x * s - (inner_x - 0.25)) / (outer_x - inner_x + 0.65)).clamp(-0.1, 1.1);
            if !(0.0..=1.0).contains(&t) {
                continue;
            }
            let (_, lo, hi) = brow_band(t, inner_x, outer_x, top_y);
            let edge =
                smoothstep(lo - 0.12, lo + 0.12, p.y) * smoothstep(hi + 0.12, hi - 0.12, p.y);
            // Thinner at the edges and the tail, so the brow has soft edges.
            let keep = edge * (1.0 - 0.35 * t);
            let rr = rand01(seed ^ 0x777, idx * 64 + h);
            if rr > keep {
                continue;
            }
            let length = 0.0075 + 0.003 * (1.0 - t) + 0.002 * rand01(seed ^ 0x99, idx * 64 + h);
            out.push(BrowRoot {
                tri: *f,
                bary,
                along: t,
                length,
                rand: rand01(seed ^ 0x4242, idx * 64 + h),
            });
        }
    }
    out
}

fn build_globe(open: &EyeOpening, positions: &[Vec3], look_at: Vec3) -> EyeGlobe {
    let margin: Vec<Vec3> = open
        .upper
        .iter()
        .chain(&open.lower)
        .map(|&i| positions[i as usize])
        .collect();
    let centroid = margin.iter().copied().sum::<Vec3>() / margin.len() as f32;
    // Scale: opening width relative to the mean mesh (2.6 cm).
    let width = open
        .upper
        .first()
        .zip(open.upper.last())
        .map(|(&a, &b)| (positions[a as usize] - positions[b as usize]).length())
        .unwrap_or(0.026);
    let radius = 0.0119 * (width / 0.0262).clamp(0.85, 1.15);
    // Fit the centre with a fixed radius (Gauss-Newton), starting behind the opening.
    let mut c = centroid - Vec3::Z * (radius * 0.9);
    for _ in 0..30 {
        let mut jtj = bevy_math::Mat3::ZERO;
        let mut jtr = Vec3::ZERO;
        for &p in &margin {
            let d = p - c;
            let l = d.length().max(1e-6);
            let u = -d / l;
            let res = l - radius;
            jtj += bevy_math::Mat3::from_cols(u * u.x, u * u.y, u * u.z);
            jtr += u * res;
        }
        // Keep the globe behind the opening: a weak prior on depth.
        jtj += bevy_math::Mat3::from_diagonal(Vec3::splat(0.05 * margin.len() as f32));
        let prior = c - (centroid - Vec3::Z * (radius * 0.9));
        jtr += prior * (0.05 * margin.len() as f32);
        let step = jtj.inverse() * jtr;
        c -= step;
        if step.length() < 1e-8 {
            break;
        }
    }
    let gaze = (look_at - c).normalize_or(Vec3::Z);
    // Eyeball surface: the opening's triangles, subdivided, on the globe.
    // Each point's radius is interpolated from the margin points' radii, so the
    // surface meets the lid margin exactly.
    let rad: HashMap<u32, f32> = open
        .upper
        .iter()
        .chain(&open.lower)
        .map(|&i| (i, (positions[i as usize] - c).length()))
        .collect();
    let n = 20usize;
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    for f in &open.faces {
        let pa = positions[f[0] as usize];
        let pb = positions[f[1] as usize];
        let pc = positions[f[2] as usize];
        let ra = rad.get(&f[0]).copied().unwrap_or(radius);
        let rb = rad.get(&f[1]).copied().unwrap_or(radius);
        let rc = rad.get(&f[2]).copied().unwrap_or(radius);
        let base = pos.len() as u32;
        let mut row_start = Vec::new();
        for i in 0..=n {
            row_start.push(pos.len() as u32 - base);
            for j in 0..=(n - i) {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                let w = 1.0 - u - v;
                let p = pa * w + pb * u + pc * v;
                // Bulge towards the sphere in the interior (radius blend) but keep
                // at least the flat triangle (never sink behind the lids' plane).
                let r = ra * w + rb * u + rc * v;
                let interior = (u * v * w * 27.0).min(1.0);
                let rr = r * (1.0 - interior) + radius.max(r) * interior;
                let d = (p - c).normalize_or(Vec3::Z);
                pos.push(c + d * rr.max((p - c).length() * 0.999));
            }
        }
        for i in 0..n {
            for j in 0..(n - i) {
                let a = base + row_start[i] + j as u32;
                let b = base + row_start[i + 1] + j as u32;
                idx.extend_from_slice(&[a, b, a + 1]);
                if j + 1 < n - i {
                    idx.extend_from_slice(&[a + 1, b, b + 1]);
                }
            }
        }
    }
    EyeGlobe {
        side: open.side,
        centre: c,
        radius,
        gaze,
        iris_radius: 0.0059 * (radius / 0.0119),
        pupil_radius: 0.0019 * (radius / 0.0119),
        positions: pos,
        indices: idx,
        upper_margin: open.upper.iter().map(|&i| positions[i as usize]).collect(),
        lower_margin: open.lower.iter().map(|&i| positions[i as usize]).collect(),
    }
}

/// A few ready faces (head weights chosen by eye from the learned space;
/// symmetric, near the population mean, which reads as attractive).
#[must_use]
pub fn face_preset(index: usize) -> FaceParams {
    let mut p = FaceParams::default();
    match index % 4 {
        0 => {
            p.head[0] = -1.6;
            p.head[1] = -1.4;
            p.head[2] = -0.6;
            p.sex_spectrum = 0.0;
            p.melanin = 0.22;
            p.iris = IrisColour::Hazel;
            p.hair_colour = Vec3::new(0.05, 0.03, 0.017);
        }
        1 => {
            p.sex_spectrum = 1.0;
            p.melanin = 0.3;
            p.iris = IrisColour::Brown;
            p.age_years = 34.0;
            p.hair_colour = Vec3::new(0.03, 0.02, 0.013);
        }
        2 => {
            p.head[0] = -1.8;
            p.head[1] = -1.0;
            p.head[2] = -1.0;
            p.sex_spectrum = 0.0;
            p.melanin = 0.78;
            p.iris = IrisColour::Brown;
            p.age_years = 26.0;
            p.hair_colour = Vec3::new(0.012, 0.009, 0.007);
        }
        _ => {
            p.sex_spectrum = 1.0;
            p.melanin = 0.12;
            p.iris = IrisColour::Blue;
            p.age_years = 52.0;
            p.hair_colour = Vec3::new(0.09, 0.06, 0.035);
        }
    }
    p.seed = 11 + index as u32 * 101;
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lip_weight_is_on_the_mouth_only() {
        assert!(lip_weight(Vec3::new(0.0, 156.1, 14.3)) > 0.9);
        assert!(lip_weight(Vec3::new(0.0, 155.2, 14.1)) > 0.9);
        assert!(lip_weight(Vec3::new(0.0, 158.0, 14.5)) < 0.01);
        assert!(lip_weight(Vec3::new(3.5, 155.6, 12.0)) < 0.01);
    }

    #[test]
    fn hash_is_spread() {
        let m: f32 = (0..1000).map(|i| rand01(3, i)).sum::<f32>() / 1000.0;
        assert!((m - 0.5).abs() < 0.05);
    }
}
