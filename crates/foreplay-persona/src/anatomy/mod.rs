// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona's anatomy layer: real structure under the skin of feet and hands.
//!
//! The learned body (Meta's MHR shape space) gives each person's overall
//! volume, but its feet are toeless "socks" and its hands smooth gloves. This
//! layer puts bones, muscle bellies, tendons, fat pads and nails under the
//! skin and makes the skin the outer surface of that tissue:
//!
//! - [`FootAnatomy::new`] measures a body's foot, grows toe joints, and fits
//!   the foot atlas ([`foot`]) to it.
//! - [`FootAnatomy::build_skin`] meshes the rest-pose skin once (new topology
//!   with five toes and nails) and gives every vertex skin weights.
//! - [`FootAnatomy::pose_skin`] poses the tissue (bones turn with joints,
//!   muscles keep their volume, tendons re-route, fat pads spread on the
//!   floor) and settles the same skin vertices onto it. Run it offline to
//!   bake close-up poses, or per frame for hero shots.
//!
//! Lean bodies pull the learned surface in further, so tendons, bone edges
//! and muscle bellies show; heavier bodies cover them with more fat.

pub mod definition;
pub mod field;
pub mod foot;
pub mod hand;
pub mod rig;
pub mod tissue;

use bevy_math::{Affine3A, Mat3, Vec3};

pub use definition::{definition_muscles, muscle_cover, sculpt_definition, DefinitionMuscle, DefinitionParams};
pub use field::{mesh_sdf, surface_nets, Fade, Grid, SkinField};
pub use foot::{add_toe_joints, foot_tissues, FootFrame, FootJoints, Side, TissueParams};
pub use hand::{HandAnatomy, HandFrame, HandJoints};
pub use rig::{PersonaRig, RigError};
pub use tissue::{PosedTissue, Shape, Tied, Tissue, TissueGroup, TissueKind};

/// A skin mesh made from the anatomy, with skin weights.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExtremitySkin {
    /// Rest positions, metres.
    pub positions: Vec<Vec3>,
    /// Triangles.
    pub indices: Vec<u32>,
    /// Up to four joints per vertex.
    pub joints: Vec<[u32; 4]>,
    /// Matching weights (sum 1).
    pub weights: Vec<[f32; 4]>,
    /// 1 on nail plates, 0 on skin.
    pub nail: Vec<f32>,
}

/// Foot anatomy fitted to one body.
#[derive(Debug, Clone, PartialEq)]
pub struct FootAnatomy {
    pub frame: FootFrame,
    pub joints: FootJoints,
    pub tissues: Vec<Tissue>,
    pub params: TissueParams,
    /// Height above the floor where the new skin hands over to the body mesh.
    pub cut: f32,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl FootAnatomy {
    /// Fits the foot anatomy to `body` (with its `faces`) and adds toe joints
    /// to `rig` and `joints` (from [`PersonaRig::fit_joints`]).
    #[must_use]
    pub fn new(
        rig: &mut PersonaRig,
        body: &[Vec3],
        faces: &[[u32; 3]],
        joints: &mut Vec<Vec3>,
        side: Side,
        params: TissueParams,
    ) -> Self {
        let frame = FootFrame::measure(rig, body, joints, side);
        let fj = add_toe_joints(rig, joints, &frame);
        let tissues = foot_tissues(&frame, &fj, rig, joints, params);
        let cut = 0.135 * frame.scale();
        let mut foot = Self { frame, joints: fj, tissues, params, cut };
        foot.fit_to_body(body, faces);
        foot
    }

    /// Seats every tissue under this person's skin: wherever a tissue would
    /// reach past the learned surface, it moves inward along the surface
    /// normal until its outside (shape plus cover) just meets the surface.
    /// Tissue then shows through only as much as the lean pull-in allows,
    /// never as a ridge stuck onto the skin. Toes are left alone (the
    /// learned foot has none).
    pub fn fit_to_body(&mut self, body: &[Vec3], faces: &[[u32; 3]]) {
        let mut g = self.grid(0.0015);
        let tris = self.body_tris(body, faces);
        mesh_sdf(&mut g, body, &tris, 0.03);
        let f = &self.frame;
        let fade_from = 0.58 * f.length;
        let grad = |p: Vec3| {
            let h = 0.0015;
            Vec3::new(
                g.sample(p + Vec3::X * h, 0.03) - g.sample(p - Vec3::X * h, 0.03),
                g.sample(p + Vec3::Y * h, 0.03) - g.sample(p - Vec3::Y * h, 0.03),
                g.sample(p + Vec3::Z * h, 0.03) - g.sample(p - Vec3::Z * h, 0.03),
            )
            .normalize_or(Vec3::ZERO)
        };
        let seat = |pt: &mut Vec3, reach: f32| {
            if (*pt - f.origin).dot(f.fwd) > fade_from || (*pt - f.origin).y > self.cut - 0.01 {
                return;
            }
            for _ in 0..4 {
                let raw = g.sample(*pt, 0.03);
                let over = reach + raw; // > 0: pokes out past the surface
                if over <= 0.0 {
                    break;
                }
                let n = grad(*pt);
                if n == Vec3::ZERO {
                    break;
                }
                *pt -= n * over;
            }
        };
        for t in &mut self.tissues {
            if t.group != TissueGroup::Body || t.kind == TissueKind::Fat {
                continue;
            }
            let cover = t.cover;
            match &mut t.shape {
                Shape::Chain { points, radii } => {
                    for (q, r) in points.iter_mut().zip(radii.iter()) {
                        seat(&mut q.rest, r + cover);
                    }
                }
                Shape::Ellipsoid { center, radii, .. } => {
                    seat(&mut center.rest, radii.max_element() + cover);
                }
                Shape::Nail { .. } => {}
            }
        }
    }

    fn local(&self, p: Vec3) -> Vec3 {
        let d = p - self.frame.origin;
        Vec3::new(d.dot(self.frame.fwd), d.y, d.dot(self.frame.lat))
    }

    /// True for body-mesh vertices the new skin replaces (below the cut).
    #[must_use]
    pub fn replaces(&self, p: Vec3) -> bool {
        let l = self.local(p);
        l.y < self.cut && l.z.abs() < 0.10 && l.x > -0.08 && l.x < self.frame.length + 0.06
    }

    /// Body-mesh faces to keep when drawing with the new skin.
    #[must_use]
    pub fn keep_body_face(&self, body: &[Vec3], f: [u32; 3]) -> bool {
        !f.iter().all(|&i| self.replaces(body[i as usize]))
    }

    fn grid(&self, voxel: f32) -> Grid {
        let f = &self.frame;
        let axes = Mat3::from_cols(f.fwd, f.up, f.lat);
        let w = f.width * 0.5 + 0.035;
        Grid::new(
            f.origin,
            axes,
            Vec3::new(-0.035, -0.03, -w),
            Vec3::new(f.length + 0.025, self.cut + 0.012, w),
            voxel,
            0.0,
        )
    }

    fn body_tris(&self, body: &[Vec3], faces: &[[u32; 3]]) -> Vec<[u32; 3]> {
        faces
            .iter()
            .copied()
            .filter(|t| {
                t.iter().all(|&i| {
                    let l = self.local(body[i as usize]);
                    l.y < self.cut + 0.04 && l.z.abs() < 0.11 && l.x > -0.09 && l.x < self.frame.length + 0.08
                })
            })
            .collect()
    }

    /// The skin field for posed joints. `posed_body` is the body mesh posed by
    /// the same joints (its learned volume is blended in); `floor` presses the
    /// sole and fat pads flat.
    #[must_use]
    pub fn field(&self, world: &[Affine3A], posed_body: &[Vec3], faces: &[[u32; 3]], floor: Option<f32>, voxel: f32) -> SkinField {
        let sc = self.frame.scale();
        let mut g = self.grid(voxel);
        let tris = self.body_tris(posed_body, faces);
        mesh_sdf(&mut g, posed_body, &tris, 0.012);
        let fl = floor.map(|y| tissue::Floor { y });
        SkinField {
            tissues: self.tissues.iter().map(|t| t.pose(world, fl)).collect(),
            body: Some(g),
            shrink: self.params.shrink(),
            allow: 0.0012 * sc,
            k_limit: 0.004 * sc,
            shrink_taper: Some(Fade {
                origin: self.frame.origin,
                dir: self.frame.up,
                start: self.cut - 0.045 * sc,
                end: self.cut - 0.012 * sc,
            }),
            fade: Some(Fade {
                origin: self.frame.origin,
                dir: self.frame.fwd,
                start: 0.56 * self.frame.length,
                end: 0.80 * self.frame.length,
            }),
            k_body: 0.0065 * sc,
            k_digit: 0.0045 * sc,
            k_join: 0.0085 * sc,
            floor,
            limit_digits: false,
        }
    }

    /// Meshes the rest-pose skin (new topology with toes and nails) and gives
    /// it skin weights: toes follow their own joints, the rest copies the
    /// nearest body-mesh vertex.
    #[must_use]
    pub fn build_skin(&self, rig: &PersonaRig, joints: &[Vec3], body: &[Vec3], faces: &[[u32; 3]], voxel: f32) -> ExtremitySkin {
        let world = rig.world_transforms(joints, &[]);
        let field = self.field(&world, body, faces, Some(self.frame.origin.y), voxel);
        let mut g = self.grid(voxel);
        field.sample_into(&mut g);
        let (pos, idx) = surface_nets(&g);
        // Keep the part below the cut (plus one row of overlap).
        let below = |p: Vec3| self.local(p).y <= self.cut;
        let mut keep = vec![false; pos.len()];
        let mut tris = Vec::new();
        for t in idx.chunks_exact(3) {
            if t.iter().any(|&i| below(pos[i as usize])) {
                tris.extend_from_slice(t);
                for &i in t {
                    keep[i as usize] = true;
                }
            }
        }
        let mut remap = vec![u32::MAX; pos.len()];
        let mut positions = Vec::new();
        for (i, p) in pos.iter().enumerate() {
            if keep[i] {
                remap[i] = positions.len() as u32;
                positions.push(*p);
            }
        }
        let indices: Vec<u32> = tris.iter().map(|&i| remap[i as usize]).collect();
        let mut skin = ExtremitySkin { positions, indices, ..Default::default() };
        self.weigh(&mut skin, rig, body, &field);
        smooth_weights(&mut skin, 12);
        skin.nail = nail_mask(&field, &skin.positions);
        skin
    }

    fn weigh(&self, skin: &mut ExtremitySkin, rig: &PersonaRig, body: &[Vec3], field: &SkinField) {
        // Nearest body vertex via a hash grid over the replaced region.
        let cell = 0.006;
        let key = |p: Vec3| ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32, (p.z / cell).floor() as i32);
        let mut map: std::collections::HashMap<(i32, i32, i32), Vec<u32>> = std::collections::HashMap::new();
        for (i, p) in body.iter().enumerate() {
            let l = self.local(*p);
            if l.y < self.cut + 0.03 && l.z.abs() < 0.11 && l.x > -0.09 && l.x < self.frame.length + 0.08 {
                map.entry(key(*p)).or_default().push(i as u32);
            }
        }
        let k = rig.influences;
        let toe_chains: Vec<(Vec<Vec3>, [usize; 3])> = (0..5)
            .map(|i| {
                let jt = self.joints.toes[i];
                let pts: Vec<Vec3> = self
                    .tissues
                    .iter()
                    .find(|t| t.group == TissueGroup::Digit(i as u8) && t.kind == TissueKind::Muscle)
                    .map(|t| match &t.shape {
                        Shape::Chain { points, .. } => points.iter().map(|q| q.rest).collect(),
                        _ => Vec::new(),
                    })
                    .unwrap_or_default();
                (pts, jt)
            })
            .collect();
        for &p in &skin.positions {
            let mut acc: Vec<(u32, f32)> = Vec::new();
            // Body part.
            let (kx, ky, kz) = key(p);
            let mut best = (f32::MAX, 0u32);
            for r in 1..4 {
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
            // Digit part: which toe, and how much.
            let (bv, dv) = field_parts(field, p);
            let (ti, dmin) = dv
                .iter()
                .enumerate()
                .take(5)
                .map(|(i, d)| (i, *d))
                .fold((0, f32::MAX), |a, b| if b.1 < a.1 { b } else { a });
            let w_dig = if dmin < f32::MAX { smoothstep(-0.004, 0.010, bv - dmin) } else { 0.0 };
            if w_dig < 1.0 {
                let vi = best.1 as usize;
                for s in 0..k {
                    let w = rig.skin_weight[vi * k + s];
                    if w > 0.0 {
                        acc.push((rig.skin_joint[vi * k + s], w * (1.0 - w_dig)));
                    }
                }
            }
            if w_dig > 0.0 {
                let (pts, jt) = &toe_chains[ti];
                // Distance along the chain decides the phalanx.
                let mut t_best = (f32::MAX, 0.0_f32);
                let mut run = 0.0;
                let mut stops = Vec::new();
                for wdw in pts.windows(2) {
                    let (a, b) = (wdw[0], wdw[1]);
                    let ab = b - a;
                    let u = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
                    let d = (a + ab * u - p).length();
                    if d < t_best.0 {
                        t_best = (d, run + u * ab.length());
                    }
                    run += ab.length();
                    stops.push(run);
                }
                let along = t_best.1;
                // Joint positions along the chain: MTP at the start, then PIP, DIP.
                let pip_at = (self.joint_rest(jt[1]) - pts[0]).length();
                let dip_at = (self.joint_rest(jt[2]) - pts[0]).length();
                let blend = 0.0025 * self.frame.scale();
                let w_pip = smoothstep(pip_at - blend, pip_at + blend, along);
                let w_dip = if ti == 0 { 0.0 } else { smoothstep(dip_at - blend, dip_at + blend, along) };
                acc.push((jt[0] as u32, w_dig * (1.0 - w_pip)));
                acc.push((jt[1] as u32, w_dig * (w_pip - w_dip)));
                if ti != 0 {
                    acc.push((jt[2] as u32, w_dig * w_dip));
                }
            }
            // Merge, keep the four largest, renormalise.
            let mut merged: Vec<(u32, f32)> = Vec::new();
            for (j, w) in acc {
                if let Some(e) = merged.iter_mut().find(|e| e.0 == j) {
                    e.1 += w;
                } else {
                    merged.push((j, w));
                }
            }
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

    fn joint_rest(&self, j: usize) -> Vec3 {
        // Toe joint rest positions are the toe tissue's tied points; read them
        // back from the knuckle and chain data by joint index.
        for t in &self.tissues {
            if let Shape::Chain { points, .. } = &t.shape {
                for q in points {
                    if q.joint == j {
                        return q.rest;
                    }
                }
            }
        }
        self.frame.origin
    }

    /// Meshes the posed skin afresh (new topology each pose; clean for any
    /// pose, for offline bakes and stills). Returns positions and triangles
    /// below the hand-over to the body mesh, and the nail mask.
    #[must_use]
    pub fn posed_mesh(&self, world: &[Affine3A], posed_body: &[Vec3], faces: &[[u32; 3]], floor: Option<f32>, voxel: f32) -> (Vec<Vec3>, Vec<u32>, Vec<f32>) {
        let field = self.field(world, posed_body, faces, floor, voxel);
        let f = &self.frame;
        let w = f.width * 0.5 + 0.06;
        let mut g = Grid::new(
            f.origin,
            Mat3::from_cols(f.fwd, f.up, f.lat),
            Vec3::new(-0.06, -0.06, -w),
            Vec3::new(f.length + 0.06, self.cut + 0.012, w),
            voxel,
            0.0,
        );
        field.sample_into(&mut g);
        let (pos, idx) = surface_nets(&g);
        let below = |p: Vec3| self.local(p).y <= self.cut;
        let tris: Vec<u32> = idx
            .chunks_exact(3)
            .filter(|t| t.iter().any(|&i| below(pos[i as usize])))
            .flatten()
            .copied()
            .collect();
        let nail = nail_mask(&field, &pos);
        (pos, tris, nail)
    }

    /// Poses the skin: linear-blend first, then settles onto the posed tissue.
    #[must_use]
    pub fn pose_skin(&self, skin: &ExtremitySkin, world: &[Affine3A], posed_body: &[Vec3], faces: &[[u32; 3]], floor: Option<f32>, voxel: f32) -> Vec<Vec3> {
        let field = self.field(world, posed_body, faces, floor, voxel);
        settle_skin(skin, world, &field)
    }
}

/// Linear-blend skins `skin` by `world`, then settles it onto `field` with a
/// smoothed correction (neighbours move together, no flaps).
#[must_use]
pub fn settle_skin(skin: &ExtremitySkin, world: &[Affine3A], field: &SkinField) -> Vec<Vec3> {
    let mut v: Vec<Vec3> = skin
        .positions
        .iter()
        .zip(skin.joints.iter().zip(&skin.weights))
        .map(|(p, (js, ws))| {
            let mut o = Vec3::ZERO;
            for s in 0..4 {
                if ws[s] > 0.0 {
                    o += world[js[s] as usize].transform_point3(*p) * ws[s];
                }
            }
            o
        })
        .collect();
    let lbs = v.clone();
    field.settle(&mut v, 10);
    let adj = adjacency(skin);
    let mut d: Vec<Vec3> = v.iter().zip(&lbs).map(|(a, b)| *a - *b).collect();
    for _ in 0..4 {
        d = (0..d.len())
            .map(|i| {
                let n = adj[i].len().max(1) as f32;
                let avg = adj[i].iter().map(|&u| d[u as usize]).sum::<Vec3>() / n;
                d[i] * 0.5 + avg * 0.5
            })
            .collect();
    }
    let mut v: Vec<Vec3> = lbs.iter().zip(&d).map(|(a, b)| *a + *b).collect();
    // One last short settle restores detail the smoothing softened.
    field.settle(&mut v, 3);
    v
}

fn adjacency(skin: &ExtremitySkin) -> Vec<Vec<u32>> {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); skin.positions.len()];
    for t in skin.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3]);
            if !adj[a].contains(&b) {
                adj[a].push(b);
                adj[b as usize].push(a as u32);
            }
        }
    }
    adj
}

/// Body and per-digit parts of a skin field at `p` (for skin weights).
fn field_parts(f: &SkinField, p: Vec3) -> (f32, [f32; 8]) {
    let (b, d, _) = f.parts(p);
    (b, d)
}

/// Diffuses skin weights over the mesh so joints hand over gradually (no
/// crease where a toe's weight meets the foot's).
fn smooth_weights(skin: &mut ExtremitySkin, iterations: usize) {
    let n = skin.positions.len();
    let adj = adjacency(skin);
    for _ in 0..iterations {
        let mut next_j = skin.joints.clone();
        let mut next_w = skin.weights.clone();
        for v in 0..n {
            let mut acc: Vec<(u32, f32)> = Vec::with_capacity(12);
            let mut add = |j: u32, w: f32| {
                if w <= 0.0 {
                    return;
                }
                if let Some(e) = acc.iter_mut().find(|e| e.0 == j) {
                    e.1 += w;
                } else {
                    acc.push((j, w));
                }
            };
            for s in 0..4 {
                add(skin.joints[v][s], skin.weights[v][s] * 0.5);
            }
            let k = 0.5 / adj[v].len().max(1) as f32;
            for &u in &adj[v] {
                for s in 0..4 {
                    add(skin.joints[u as usize][s], skin.weights[u as usize][s] * k);
                }
            }
            acc.sort_by(|a, b| b.1.total_cmp(&a.1));
            acc.truncate(4);
            let sum: f32 = acc.iter().map(|e| e.1).sum::<f32>().max(1e-6);
            let mut js = [0u32; 4];
            let mut ws = [0.0f32; 4];
            for (s, e) in acc.iter().enumerate() {
                js[s] = e.0;
                ws[s] = e.1 / sum;
            }
            next_j[v] = js;
            next_w[v] = ws;
        }
        skin.joints = next_j;
        skin.weights = next_w;
    }
}

fn nail_mask(field: &SkinField, pos: &[Vec3]) -> Vec<f32> {
    let nails: Vec<&PosedTissue> = field.tissues.iter().filter(|t| t.kind == TissueKind::Nail).collect();
    pos.iter()
        .map(|&p| {
            let d = nails.iter().map(|t| t.sdf(p)).fold(f32::MAX, f32::min);
            1.0 - smoothstep(0.0002, 0.0010, d)
        })
        .collect()
}
