// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reads the face of any adult head model into our own face numbers: the
//! 170 shapes of [`ScanFaces`], learned from real heads. The result is numbers
//! only and always a believable face, because a change that real people do not
//! have costs more than it gains.
//!
//! The model needs no marks and no particular mesh. Our mean head is laid
//! over it, and each round every point of our face looks for the nearest
//! skin of the model that looks the same way; then the move, turn, size and
//! face that bring all of them closest are solved together.

use crate::basis::{Basis, head_size_offset};
use crate::body_fit::{BodyFit, BodyPreset, FitError, FitMesh};
use crate::body_wrap::TriGrid;
use crate::person::{Person, PersonError, PersonRecipe};
use crate::scan_bake::{HeadAlignment, align_head_pose_for_fit};
use crate::scan_face::{IDENTITY, ScanFaces};
use bevy_math::{DMat3, DQuat, DVec3};

/// Move, turn and size, then the face.
const N: usize = 7 + IDENTITY;

/// How [`fit_face`] runs.
#[derive(Clone, Copy, Debug)]
pub struct FaceOptions {
    pub rounds: usize,
    /// How unsure the model's skin is, metres. Larger keeps the face closer to
    /// the average, for rough or stylised models.
    pub noise_m: f64,
}

impl Default for FaceOptions {
    fn default() -> Self {
        Self { rounds: 40, noise_m: 0.0008 }
    }
}

/// A face read off a model.
#[derive(Clone, Debug)]
pub struct FaceFit {
    /// For [`Person::with_scan_face`], with `scan_face: 1.0`.
    pub face: Vec<f32>,
    /// Average distance from our face to the model's skin, millimetres: the
    /// average face laid over the model, and the fitted one.
    pub before_mm: f32,
    pub after_mm: f32,
    /// Size of the model's head over the size of ours before the fit.
    pub size: f32,
    /// How unusual the face is: 1 is as far from the average as real people
    /// are, much more means that the model is stylised.
    pub unusual: f32,
}

/// Where our mean head stands: `size * turn * p + at`.
#[derive(Clone, Copy, Debug)]
struct Place {
    size: f64,
    turn: DQuat,
    at: DVec3,
}

impl Place {
    fn of(&self, p: DVec3) -> DVec3 {
        self.turn * p * self.size + self.at
    }

    /// The place that brings the points `a` nearest to their twins `b`.
    fn between(a: &[DVec3], b: &[DVec3]) -> Self {
        let n = a.len().max(1) as f64;
        let (ma, mb) = (a.iter().sum::<DVec3>() / n, b.iter().sum::<DVec3>() / n);
        let mut h = DMat3::ZERO;
        let mut spread = 0.0;
        for (p, q) in a.iter().zip(b) {
            let (p, q) = (*p - ma, *q - mb);
            h += DMat3::from_cols(q * p.x, q * p.y, q * p.z);
            spread += p.length_squared();
        }
        // the turn nearest to `h`, by repeated averaging with its inverse
        let mut r = h * (1.0 / h.determinant().abs().cbrt().max(1e-18));
        for _ in 0..40 {
            r = (r + r.inverse().transpose()) * 0.5;
        }
        let turn = DQuat::from_mat3(&r).normalize();
        let along: f64 = a.iter().zip(b).map(|(p, q)| (turn * (*p - ma)).dot(*q - mb)).sum();
        let size = along / spread.max(1e-18);
        Self { size, turn, at: mb - turn * ma * size }
    }
}

fn d(p: [f32; 3]) -> DVec3 {
    DVec3::from(p.map(f64::from))
}

/// The head of the people mesh with everything the fit needs.
struct Head {
    /// Mean place of each vertex that a face moves.
    mean: Vec<DVec3>,
    /// `shape[i * IDENTITY + k]`: how one spread of number `k` moves it.
    shape: Vec<DVec3>,
    /// How much each vertex says about a likeness.
    weight: Vec<f64>,
    /// Triangles among those vertices.
    tris: Vec<[u32; 3]>,
}

impl Head {
    fn new() -> Self {
        let (b, f) = (Basis::builtin(), ScanFaces::builtin());
        let index = &f.identity.index;
        let mean: Vec<DVec3> = index.iter().map(|&i| d(b.base[i as usize])).collect();
        let mut shape = vec![DVec3::ZERO; index.len() * IDENTITY];
        for (k, s) in f.identity.shapes.iter().enumerate() {
            for (i, v) in s.iter().enumerate() {
                shape[i * IDENTITY + k] = d(*v) * f64::from(f.spread[k]);
            }
        }
        let mut own = vec![u32::MAX; b.base.len()];
        for (i, &v) in index.iter().enumerate() {
            own[v as usize] = i as u32;
        }
        let tris = b
            .triangles
            .iter()
            .map(|t| t.map(|i| own[i as usize]))
            .filter(|t| t.iter().all(|&i| i != u32::MAX))
            .collect();
        let at = |v: usize| d(b.base[v]);
        let (nasion, chin, cheek) = (at(NASION), at(CHIN), at(CHEEK));
        let long = nasion.y - chin.y;
        let weight = mean
            .iter()
            .map(|p| {
                // the face in front counts in full, ears and skull a little: hair hides them
                let front = ((p.z - cheek.z) / (0.25 * long) + 1.0).clamp(0.0, 1.0);
                let low = ((p.y - chin.y) / (0.15 * long) + 1.2).clamp(0.0, 1.0);
                let high = ((nasion.y + 0.75 * long - p.y) / (0.3 * long)).clamp(0.0, 1.0);
                (front * high).max(0.12) * low
            })
            .collect();
        Self { mean, shape, weight, tris }
    }

    fn row(&self, i: usize) -> &[DVec3] {
        &self.shape[i * IDENTITY..(i + 1) * IDENTITY]
    }

    fn formed(&self, z: &[f64]) -> Vec<DVec3> {
        (0..self.mean.len())
            .map(|i| self.mean[i] + self.row(i).iter().zip(z).map(|(s, z)| *s * *z).sum::<DVec3>())
            .collect()
    }

    fn normals(&self, p: &[DVec3]) -> Vec<DVec3> {
        let mut n = vec![DVec3::ZERO; p.len()];
        for t in &self.tris {
            let [a, b, c] = t.map(|i| p[i as usize]);
            let f = (b - a).cross(c - a);
            for i in t {
                n[*i as usize] += f;
            }
        }
        n.iter().map(|v| v.normalize_or(DVec3::Z)).collect()
    }
}

pub(crate) const NASION: usize = 2781;
pub(crate) const CHIN: usize = 2834;
pub(crate) const CHEEK: usize = 1037;

/// Mean weighted head correspondence residual above which [`fit_face`] runs
/// automatic pose pre-alignment via [`align_head_pose_for_fit`].
const HEAD_PREALIGN_RESIDUAL_M: f64 = 0.008;
/// Minimum weighted face coverage below which [`fit_face`] runs automatic pose
/// pre-alignment via [`align_head_pose_for_fit`].
const HEAD_PREALIGN_MIN_COVERAGE: f64 = 0.55;

/// Converts a canonicalizing [`HeadAlignment`] (`source -> basis`) into the
/// inverse [`Place`] (`basis -> source`), returning `None` if degenerate.
fn place_from_head_alignment(xf: &HeadAlignment) -> Option<Place> {
    if !xf.residual_m.is_finite() || !xf.scale.is_finite() || xf.scale <= 1e-6 {
        return None;
    }
    let q = DQuat::from_xyzw(
        f64::from(xf.rotation[0]),
        f64::from(xf.rotation[1]),
        f64::from(xf.rotation[2]),
        f64::from(xf.rotation[3]),
    );
    if !q.is_finite() || q.length_squared() <= 1e-12 {
        return None;
    }
    let t = d(xf.translation);
    if !t.is_finite() {
        return None;
    }
    let size = 1.0 / f64::from(xf.scale);
    let turn = q.normalize().inverse().normalize();
    let at = -(turn * t) * size;
    if !size.is_finite() || !turn.is_finite() || !at.is_finite() {
        return None;
    }
    Some(Place { size, turn, at })
}

/// Evaluates `(mean_residual_m, coverage_fraction)` of `head.mean` placed at
/// `start` against `model`.
fn initial_head_residual(model: &FitMesh, head: &Head, start: Place) -> (f64, f64) {
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for p in &head.mean {
        let q = start.of(*p);
        (lo, hi) = (lo.min(q), hi.max(q));
    }
    let (lo, hi) = (lo - 0.05, hi + 0.05);
    let near: Vec<[u32; 3]> = model
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            t.iter().all(|&i| (i as usize) < model.positions.len())
                && t.iter().any(|&i| {
                    let q = d(model.positions[i as usize]);
                    q.is_finite() && q.cmpge(lo).all() && q.cmple(hi).all()
                })
        })
        .collect();
    if near.is_empty() {
        return (f64::INFINITY, 0.0);
    }
    let grid = TriGrid::new(&model.positions, &near, 0.006);
    let normals = head.normals(&head.mean);
    let total: f64 = head.weight.iter().sum();
    if total <= 0.0 {
        return (f64::INFINITY, 0.0);
    }
    let (mut found, mut gap) = (0.0f64, 0.0f64);
    for i in 0..head.mean.len() {
        let w = head.weight[i];
        if w <= 0.0 {
            continue;
        }
        let q = start.of(head.mean[i]);
        let n = start.turn * normals[i];
        if let Some((_, m, far)) = grid.closest(q.as_vec3().to_array(), 0.030)
            && n.dot(d(m)) >= 0.55
        {
            found += w;
            gap += w * f64::from(far);
        }
    }
    if found <= 0.0 {
        (f64::INFINITY, 0.0)
    } else {
        (gap / found, found / total)
    }
}

/// Returns a compact head mesh for [`align_head_pose_for_fit`]. Standalone head
/// scans (`max_extent <= 0.55 m`) are returned verbatim; full-body scans are
/// cropped to a generous box around the fitted head above the shoulders.
fn crop_head_mesh(model: &FitMesh, start: Place, head: &Head) -> FitMesh {
    let (mut mlo, mut mhi) = (DVec3::MAX, DVec3::MIN);
    for p in &model.positions {
        let v = d(*p);
        if v.is_finite() {
            mlo = mlo.min(v);
            mhi = mhi.max(v);
        }
    }
    let extent = (mhi - mlo).max_element();
    if extent.is_finite() && extent <= 0.55 {
        return model.clone();
    }
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for p in &head.mean {
        let q = start.of(*p);
        lo = lo.min(q);
        hi = hi.max(q);
    }
    let crop_lo = DVec3::new(lo.x - 0.10, lo.y - 0.02, lo.z - 0.10);
    let crop_hi = DVec3::new(hi.x + 0.10, hi.y + 0.10, hi.z + 0.10);
    let in_box = |idx: u32| {
        model.positions.get(idx as usize).is_some_and(|p| {
            let q = d(*p);
            q.is_finite() && q.cmpge(crop_lo).all() && q.cmple(crop_hi).all()
        })
    };
    let mut tris: Vec<[u32; 3]> = model
        .triangles
        .iter()
        .copied()
        .filter(|t| t.iter().all(|&i| in_box(i)))
        .collect();
    if tris.len() < 12 {
        tris = model
            .triangles
            .iter()
            .copied()
            .filter(|t| {
                t.iter().all(|&i| (i as usize) < model.positions.len())
                    && t.iter().any(|&i| in_box(i))
            })
            .collect();
    }
    let mut remap = vec![u32::MAX; model.positions.len()];
    let mut positions = Vec::new();
    let mut compact_tris = Vec::with_capacity(tris.len());
    for t in tris {
        if !t.iter().all(|&i| (i as usize) < model.positions.len()) {
            continue;
        }
        let mut out = [0u32; 3];
        for (slot, &vi) in out.iter_mut().zip(&t) {
            let idx = vi as usize;
            if remap[idx] == u32::MAX {
                remap[idx] = positions.len() as u32;
                positions.push(model.positions[idx]);
            }
            *slot = remap[idx];
        }
        compact_tris.push(out);
    }
    FitMesh {
        positions,
        triangles: compact_tris,
    }
}

/// Accepts a pre-aligned head pose only when it maintains viable coverage
/// without allowing a coverage collapse relative to the initial start.
fn should_adopt_head_alignment(
    init_res_m: f64,
    init_cov: f64,
    aligned_res_m: f64,
    aligned_cov: f64,
) -> bool {
    aligned_cov >= 0.30
        && aligned_res_m.is_finite()
        && (aligned_cov > init_cov + 0.10
            || (aligned_res_m < init_res_m && aligned_cov + 0.10 >= init_cov))
}

/// Reads the face of the body that [`crate::body_fit::fit`] was made for.
///
/// When the initial head correspondence residual is high or coverage is low
/// (for example on a tilted Tripo or photogrammetry head), automatically runs
/// [`align_head_pose_for_fit`] on the head region before solving.
///
/// # Errors
/// When no head of the model is where ours is.
pub fn fit_face(body: &BodyFit, opt: &FaceOptions) -> Result<FaceFit, FitError> {
    let index = &ScanFaces::builtin().identity.index;
    let ours: Vec<DVec3> = index.iter().map(|&i| d(body.fitted.positions[i as usize])).collect();
    let mean: Vec<DVec3> = index.iter().map(|&i| d(Basis::builtin().base[i as usize])).collect();
    let start = Place::between(&mean, &ours);
    let head = Head::new();
    let (init_res_m, init_cov) = initial_head_residual(&body.source, &head, start);
    let mut chosen = start;
    if init_cov < HEAD_PREALIGN_MIN_COVERAGE || init_res_m > HEAD_PREALIGN_RESIDUAL_M {
        let head_mesh = crop_head_mesh(&body.source, start, &head);
        let xf = align_head_pose_for_fit(&head_mesh.positions, &head_mesh.triangles);
        if let Some(aligned) = place_from_head_alignment(&xf) {
            let (aligned_res_m, aligned_cov) = initial_head_residual(&body.source, &head, aligned);
            if should_adopt_head_alignment(init_res_m, init_cov, aligned_res_m, aligned_cov) {
                chosen = aligned;
            }
        }
    }
    fit_at_with_ref(&body.source, chosen, start.size, body.preset.sex, opt)
}

/// Pre-aligns an arbitrarily rotated, scaled, or translated head mesh (such as
/// a Tripo or photogrammetry output) onto [`Basis::builtin`]'s canonical head
/// frame with [`align_head_pose_for_fit`] and fits the face with no marks.
///
/// # Errors
/// When alignment fails to converge or no face skin is found.
pub fn fit_face_aligned(
    model: &FitMesh,
    sex: f32,
    opt: &FaceOptions,
) -> Result<(FaceFit, HeadAlignment), FitError> {
    let xf = align_head_pose_for_fit(&model.positions, &model.triangles);
    let start = place_from_head_alignment(&xf)
        .ok_or_else(|| FitError::BadMesh("could not align rotated head mesh".into()))?;
    let fit = fit_at_with_ref(model, start, 1.0, sex, opt)?;
    Ok((fit, xf))
}

/// Reads the face of a head that stands anywhere: `marks` are our vertices and
/// where the same points are on the model (three or more, such as the eye
/// corners, the nose tip and the chin).
///
/// # Errors
/// With fewer than three marks, or when the marks do not lie on the model.
pub fn fit_marked_face(model: &FitMesh, marks: &[(usize, [f32; 3])], sex: f32, opt: &FaceOptions) -> Result<FaceFit, FitError> {
    let base = &Basis::builtin().base;
    if marks.len() < 3 || marks.iter().any(|m| m.0 >= base.len()) {
        return Err(FitError::BadMesh("a face needs three or more marks".into()));
    }
    let (a, b): (Vec<DVec3>, Vec<DVec3>) = marks.iter().map(|m| (d(base[m.0]), d(m.1))).unzip();
    fit_at(model, Place::between(&a, &b), sex, opt)
}

fn fit_at(model: &FitMesh, start: Place, sex: f32, opt: &FaceOptions) -> Result<FaceFit, FitError> {
    fit_at_with_ref(model, start, start.size, sex, opt)
}

fn fit_at_with_ref(model: &FitMesh, start: Place, ref_size: f64, sex: f32, opt: &FaceOptions) -> Result<FaceFit, FitError> {
    let faces = ScanFaces::builtin();
    let head = Head::new();
    // only the skin near the head matters
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for p in &head.mean {
        let q = start.of(*p);
        (lo, hi) = (lo.min(q), hi.max(q));
    }
    let (lo, hi) = (lo - 0.05, hi + 0.05);
    let near: Vec<[u32; 3]> = model
        .triangles
        .iter()
        .copied()
        .filter(|t| t.iter().any(|&i| { let q = d(model.positions[i as usize]); q.cmpge(lo).all() && q.cmple(hi).all() }))
        .collect();
    let grid = TriGrid::new(&model.positions, &near, 0.006);
    let average = faces.average(sex, [1.0; 4]);
    // in spreads, away from the mean head
    let zero: Vec<f64> = (0..IDENTITY).map(|k| f64::from((average[k] - faces.origin[k]) / faces.spread[k].max(1e-9))).collect();
    let mut z = zero.clone();
    let mut place = start;
    let mut before = None;
    let total: f64 = head.weight.iter().sum();
    let rounds = opt.rounds.max(2);
    for round in 0..rounds {
        let t = round as f64 / (rounds - 1) as f64;
        let formed = head.formed(&z);
        let normals = head.normals(&formed);
        let reach = 0.030 * (1.0 - t).powi(2) + 0.006;
        // first the move alone, then broad shapes, then everything
        let trust = if t < 0.15 { 1.0e4 } else { 1.0 + 60.0 * (1.0 - t).powi(4) };
        let one = |range: std::ops::Range<usize>| {
            let mut a = vec![0.0f64; N * N];
            let mut b = vec![0.0f64; N];
            let (mut found, mut gap) = (0.0, 0.0);
            let mut row = [0.0f64; N];
            for i in range {
                let w = head.weight[i];
                if w <= 0.0 {
                    continue;
                }
                let arm = place.turn * formed[i] * place.size;
                let q = arm + place.at;
                let n = place.turn * normals[i];
                let Some((y, m, far)) = grid.closest(q.as_vec3().to_array(), reach as f32) else { continue };
                let (y, m) = (d(y), d(m));
                if n.dot(m) < 0.55 {
                    continue;
                }
                found += w;
                gap += w * f64::from(far);
                // far points pull less, they are often the wrong ones
                let s = 0.3 * reach;
                let w = w / (1.0 + (f64::from(far) / s).powi(2));
                // onto the skin in full, along it only a little
                let side = m.any_orthonormal_vector();
                for (axis, much) in [(m, 1.0), (side, 0.03), (m.cross(side), 0.03)] {
                    let w = w * much;
                    let turn = arm.cross(axis);
                    row[..3].copy_from_slice(&turn.to_array());
                    row[3..6].copy_from_slice(&axis.to_array());
                    row[6] = arm.dot(axis);
                    let back = place.turn.inverse() * axis * place.size;
                    for (r, s) in row[7..].iter_mut().zip(head.row(i)) {
                        *r = back.dot(*s);
                    }
                    let miss = axis.dot(y - q);
                    for u in 0..N {
                        let f = w * row[u];
                        b[u] += f * miss;
                        for (c, r) in a[u * N..u * N + u + 1].iter_mut().zip(&row) {
                            *c += f * r;
                        }
                    }
                }
            }
            (a, b, found, gap)
        };
        let threads = std::thread::available_parallelism().map_or(4, usize::from).min(16);
        let count = formed.len();
        let step = count.div_ceil(threads);
        let parts: Vec<_> = std::thread::scope(|s| {
            let one = &one;
            let runs: Vec<_> = (0..count).step_by(step).map(|i| s.spawn(move || one(i..(i + step).min(count)))).collect();
            runs.into_iter().map(|r| r.join().expect("a worker of the face fit failed")).collect()
        });
        let mut a = vec![0.0f64; N * N];
        let mut b = vec![0.0f64; N];
        let (mut found, mut gap) = (0.0, 0.0);
        for (pa, pb, f, g) in parts {
            a.iter_mut().zip(pa).for_each(|(x, y)| *x += y);
            b.iter_mut().zip(pb).for_each(|(x, y)| *x += y);
            found += f;
            gap += g;
        }
        if found < 0.2 * total {
            return Err(FitError::BadMesh("found no face where the head should be".into()));
        }
        let mean_gap = gap / found;
        if t >= 0.15 && before.is_none() {
            before = Some(mean_gap);
        }
        // neighbouring points say much the same: count about 400 honest ones
        let each = 400.0 / total / opt.noise_m.powi(2);
        for v in a.iter_mut().chain(&mut b) {
            *v *= each;
        }
        for k in 0..IDENTITY {
            let u = 7 + k;
            a[u * N + u] += trust;
            b[u] += trust * (zero[k] - z[k]);
        }
        // the size follows the face numbers where it can
        a[6 * N + 6] += 1.0 / 0.05f64.powi(2);
        for u in 0..7 {
            a[u * N + u] += 1.0e-6 * (1.0 + a[u * N + u]);
        }
        let step = solve(&mut a, b);
        for (z, s) in z.iter_mut().zip(&step[7..]) {
            *z += s;
        }
        // turned and sized about the origin of the head
        let turn = DVec3::new(step[0], step[1], step[2]);
        place.turn = (DQuat::from_scaled_axis(turn) * place.turn).normalize();
        place.at += DVec3::new(step[3], step[4], step[5]);
        place.size *= 1.0 + step[6].clamp(-0.2, 0.2);
    }
    let formed = head.formed(&z);
    let (mut sum, mut all) = (0.0, 0.0);
    for (p, w) in formed.iter().zip(&head.weight).filter(|(_, w)| **w > 0.5) {
        if let Some((_, _, far)) = grid.closest(place.of(*p).as_vec3().to_array(), 0.03) {
            sum += w * f64::from(far);
            all += w;
        }
    }
    let far = z.iter().zip(&zero).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / IDENTITY as f64;
    Ok(FaceFit {
        face: (0..IDENTITY).map(|k| faces.origin[k] + (z[k] as f32) * faces.spread[k]).collect(),
        before_mm: before.unwrap_or(0.0) as f32 * 1000.0,
        after_mm: (1000.0 * sum / all.max(1e-9)) as f32,
        size: (place.size / ref_size.max(1e-9)) as f32,
        unusual: far.sqrt() as f32,
    })
}

/// Solves `a x = b` for a symmetric positive matrix given by its lower half.
pub(crate) fn solve(a: &mut [f64], mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let (above, row) = a.split_at_mut(i * n);
            let s: f64 = if i == j {
                row[..j].iter().map(|x| x * x).sum()
            } else {
                row[..j].iter().zip(&above[j * n..j * n + j]).map(|(x, y)| x * y).sum()
            };
            let v = row[j] - s;
            row[j] = if i == j { v.max(1.0e-30).sqrt() } else { v / above[j * n + j] };
        }
    }
    for i in 0..n {
        let s: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    b
}

/// How much larger [`PersonRecipe::head_size`] makes a head than size 0 does.
fn head_scale(size: f32, sex: f32) -> f64 {
    let base = &Basis::builtin().base;
    let (a, b): (Vec<DVec3>, Vec<DVec3>) = ScanFaces::builtin()
        .identity
        .index
        .iter()
        .map(|&i| {
            let p = base[i as usize];
            (d(p), d(p) + d(head_size_offset(p, sex)) * f64::from(size))
        })
        .unzip();
    Place::between(&a, &b).size
}

/// A whole person read off a model: body and face as numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Likeness {
    pub body: BodyPreset,
    /// Numbers for [`ScanFaces`]; empty for a face from the seed.
    pub face: Vec<f32>,
    /// 0 very fair .. 1 very deep; `None` for the seed's own.
    pub skin_tone: Option<f32>,
    /// Optional dense rest-space residual offsets from a `.fpfacewarp` sidecar.
    pub face_warp: Option<FaceWarp>,
}

impl Likeness {
    /// Puts a body and a face together; the head gets the model's size.
    #[must_use]
    pub fn new(body: &BodyPreset, face: &FaceFit) -> Self {
        let mut body = body.clone();
        let want = head_scale(body.head_size, body.sex) * f64::from(face.size);
        let (mut lo, mut hi) = (0.0f32, 2.5f32);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if head_scale(mid, body.sex) < want { lo = mid } else { hi = mid }
        }
        body.head_size = 0.5 * (lo + hi);
        Self { body, face: face.face.clone(), skin_tone: None, face_warp: None }
    }

    /// Attaches a [`FaceWarp`] residual sidecar applied in [`Likeness::person`].
    #[must_use]
    pub fn with_face_warp(mut self, warp: FaceWarp) -> Self {
        self.face_warp = Some(warp);
        self
    }

    /// Loads optional `.fpwrap` and `.fpfacewarp` sidecars located alongside
    /// `path` (matching its stem via `path.with_extension(...)`). Missing
    /// sidecars (`ErrorKind::NotFound`) are ignored; I/O and decode errors fail.
    ///
    /// # Errors
    /// If a sidecar cannot be read (other than not found) or cannot be decoded.
    pub fn load_sidecars(&mut self, path: &std::path::Path) -> Result<(), FitError> {
        let read_optional = |p: &std::path::Path| -> Result<Option<Vec<u8>>, FitError> {
            match std::fs::read(p) {
                Ok(bytes) => Ok(Some(bytes)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(FitError::BadMesh(format!("{}: {e}", p.display()))),
            }
        };
        if self.body.wrap.is_none()
            && let Some(bytes) = read_optional(&path.with_extension("fpwrap"))?
        {
            self.body.wrap = Some(std::sync::Arc::new(crate::body_wrap::read_wrap(&bytes)?));
        }
        if let Some(bytes) = read_optional(&path.with_extension("fpfacewarp"))? {
            self.face_warp = Some(FaceWarp::from_bytes(&bytes)?);
        }
        Ok(())
    }

    /// Reads `NAME.fpperson` (or `NAME.fpbody`) and loads any `.fpwrap` and
    /// `.fpfacewarp` sidecars next to it.
    ///
    /// # Errors
    /// If the text file cannot be read or a sidecar is malformed.
    pub fn load(path: &std::path::Path) -> Result<Self, FitError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| FitError::BadMesh(format!("{}: {e}", path.display())))?;
        let mut likeness = Self::from_text(&text);
        likeness.load_sidecars(path)?;
        Ok(likeness)
    }

    /// The recipe; build with [`Likeness::person`], which knows the face too.
    #[must_use]
    pub fn recipe(&self, seed: u64) -> PersonRecipe {
        let mut r = self.body.recipe(seed);
        if !self.face.is_empty() {
            r.scan_face = 1.0;
        }
        if let Some(t) = self.skin_tone {
            r.skin_tone = t;
        }
        r
    }

    /// Builds the person. `seed` picks only what the numbers do not say.
    ///
    /// # Errors
    /// If the anatomy fit fails or an attached [`FaceWarp`] is invalid.
    pub fn person(&self, seed: u64) -> Result<Person, PersonError> {
        let mut p = if self.face.is_empty() {
            self.body.person(seed)?
        } else {
            let r = self.recipe(seed);
            let mut p = match self.body.scan {
                Some(c) => Person::from_body_and_scan_face(&r, c, &self.face)?,
                None => Person::with_scan_face(&r, &self.face)?,
            };
            if let Some(w) = self.body.wrap.as_ref().filter(|w| w.len() == p.body.rest_positions.len()) {
                p.add_rest_offsets(w);
            }
            p
        };
        if let Some(fw) = &self.face_warp {
            fw.apply(&mut p).map_err(|e| PersonError::Pose(format!("face_warp: {e}")))?;
        }
        Ok(p)
    }

    /// The same text file as [`BodyPreset::to_text`] with the face added.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = self.body.to_text();
        if !self.face.is_empty() {
            let v: Vec<String> = self.face.iter().map(|x| format!("{x:.4}")).collect();
            s += &format!("face = {}\n", v.join(", "));
        }
        if let Some(t) = self.skin_tone {
            s += &format!("skin_tone = {t:.3}\n");
        }
        s
    }

    /// Reads [`Likeness::to_text`] and every `.fpbody`, with a face or without.
    #[must_use]
    pub fn from_text(text: &str) -> Self {
        let line = |name: &str| {
            text.lines().filter_map(|l| l.split_once('=')).find(|(k, _)| k.trim() == name).map(|(_, v)| v.trim().to_string())
        };
        let mut face: Vec<f32> = line("face").map(|v| v.split(',').map(|x| x.trim().parse().unwrap_or(0.0)).collect()).unwrap_or_default();
        if !face.is_empty() {
            face.resize(IDENTITY, 0.0);
        }
        Self {
            body: BodyPreset::from_text(text),
            face,
            skin_tone: line("skin_tone").and_then(|v| v.parse().ok()),
            face_warp: None,
        }
    }
}

/// Dense rest-space residual offsets on the GNM identity face vertices,
/// layered on top of a fitted 170-vector [`Likeness`]. Kept in its own
/// `.fpfacewarp` sidecar so `.fpbody` and `.fpperson` stay backwards-compatible.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceWarp {
    /// Vertex indices into [`Person::body::rest_positions`].
    pub index: Vec<u32>,
    /// Rest-space offset per indexed vertex (metres).
    pub offsets: Vec<[f32; 3]>,
}

impl FaceWarp {
    /// Adds these rest-space offsets onto `person`.
    ///
    /// # Errors
    /// If index/offset counts differ or any vertex index is out of bounds.
    pub fn apply(&self, person: &mut Person) -> Result<(), FitError> {
        if self.index.len() != self.offsets.len() {
            return Err(FitError::BadMesh("face warp index/offset count mismatch".into()));
        }
        let n = person.body.rest_positions.len();
        let mut full = vec![[0.0f32; 3]; n];
        for (&idx, &off) in self.index.iter().zip(&self.offsets) {
            let i = idx as usize;
            if i >= n {
                return Err(FitError::BadMesh("face warp vertex index out of bounds".into()));
            }
            full[i] = off;
        }
        person.add_rest_offsets(&full);
        Ok(())
    }

    /// Binary `.fpfacewarp` format: `FPFW1\0`, u32 LE count, count × u32 LE
    /// vertex index, count × 3 × i16 LE in tenths of a millimetre.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let count = self.index.len();
        let mut out = Vec::with_capacity(10 + count * 10);
        out.extend_from_slice(b"FPFW1\0");
        out.extend_from_slice(&(count as u32).to_le_bytes());
        for &idx in &self.index {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        for v in &self.offsets {
            for a in v {
                let q = (a * 10_000.0).round().clamp(-32767.0, 32767.0) as i16;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        out
    }

    /// Reads [`FaceWarp::to_bytes`].
    ///
    /// # Errors
    /// If the bytes are not a valid `.fpfacewarp` file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FitError> {
        if bytes.len() < 10 || &bytes[..6] != b"FPFW1\0" {
            return Err(FitError::BadMesh("not a .fpfacewarp file".into()));
        }
        let count = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
        if bytes.len() != 10 + count * 10 {
            return Err(FitError::BadMesh(".fpfacewarp has the wrong length".into()));
        }
        let mut index = Vec::with_capacity(count);
        for i in 0..count {
            let o = 10 + i * 4;
            index.push(u32::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
            ]));
        }
        let base = 10 + count * 4;
        let mut offsets = Vec::with_capacity(count);
        for i in 0..count {
            let o = base + i * 6;
            let g = |k: usize| {
                f32::from(i16::from_le_bytes([bytes[o + k], bytes[o + k + 1]])) / 10_000.0
            };
            offsets.push([g(0), g(2), g(4)]);
        }
        Ok(Self { index, offsets })
    }
}

/// Computes a smooth, bounded dense residual warp on the GNM identity face
/// vertices (`ScanFaces::builtin().identity.index`) on top of an already-fitted
/// `face_person`. Returns `(warp, before_mm, after_mm)`.
///
/// # Errors
/// If `face_person` cannot be posed or its mesh has no matching face vertices.
pub fn fit_face_warp(
    body: &BodyFit,
    face_person: &Person,
    max_offset_m: f32,
) -> Result<(FaceWarp, f32, f32), FitError> {
    let index = ScanFaces::builtin().identity.index.clone();
    let max_d = max_offset_m.clamp(0.001, 0.03);
    let mats = face_person.bone_matrices(&body.pose)?;
    let posed: Vec<[f32; 3]> = face_person
        .skin(&mats)
        .into_iter()
        .map(|v| [v[0] + body.shift[0], v[1] + body.shift[1], v[2] + body.shift[2]])
        .collect();
    let tris = face_person.triangles();
    let mut vn = vec![[0.0f32; 3]; posed.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| posed[i as usize]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let f = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &i in t {
            let s = &mut vn[i as usize];
            s[0] += f[0];
            s[1] += f[1];
            s[2] += f[2];
        }
    }
    for n in &mut vn {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        *n = if l > 1e-12 {
            [n[0] / l, n[1] / l, n[2] / l]
        } else {
            [0.0, 0.0, 1.0]
        };
    }

    // Crop source triangles to a tight box around the face vertices.
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &idx in &index {
        let p = posed[idx as usize];
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] - 0.04);
            hi[k] = hi[k].max(p[k] + 0.04);
        }
    }
    let src = &body.source;
    let near: Vec<[u32; 3]> = src
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            t.iter().any(|&i| {
                let q = src.positions[i as usize];
                (0..3).all(|k| q[k] >= lo[k] && q[k] <= hi[k])
            })
        })
        .collect();
    if near.is_empty() {
        return Err(FitError::BadMesh("found no face triangles for face warp".into()));
    }
    let grid = TriGrid::new(&src.positions, &near, 0.006);

    let mut local_of = vec![u32::MAX; posed.len()];
    for (li, &idx) in index.iter().enumerate() {
        local_of[idx as usize] = li as u32;
    }
    let mut nb = vec![Vec::<usize>::new(); index.len()];
    let mut active_tris = Vec::new();
    for &t in tris {
        let touched = t.iter().any(|&i| local_of[i as usize] != u32::MAX);
        if touched {
            active_tris.push(t);
        }
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (la, lb) = (local_of[a as usize], local_of[b as usize]);
            if la != u32::MAX && lb != u32::MAX {
                if !nb[la as usize].contains(&(lb as usize)) {
                    nb[la as usize].push(lb as usize);
                }
                if !nb[lb as usize].contains(&(la as usize)) {
                    nb[lb as usize].push(la as usize);
                }
            }
        }
    }

    // Coarse-to-fine multi-round iterative correspondence with Taubin lambda/mu
    // shrinkage-free smoothing between rounds so sharp ridges (nose, lips,
    // nostrils, eyelids, brow) retain volume while suppressing single-vertex spikes.
    let radii = [max_d, max_d * 0.65, max_d * 0.40];
    let taubin_iters = [2usize, 2usize, 1usize];
    let taubin_lambda = 0.45f32;
    let taubin_mu = -0.47f32;
    let mut delta = vec![[0.0f32; 3]; index.len()];
    let mut cur_posed = posed.clone();
    let mut cur_vn = vn;
    let (mut before_sum, mut before_n) = (0.0f64, 0usize);

    let taubin_step = |buf: &mut [[f32; 3]], nb: &[Vec<usize>], weight: f32| {
        let prev = buf.to_vec();
        for i in 0..buf.len() {
            let deg = nb[i].len();
            if deg == 0 {
                continue;
            }
            // Use damped forward Laplacian on low-degree open boundary vertices
            // so the inflate step cannot amplify edge ripples.
            if weight < 0.0 && deg < 3 {
                continue;
            }
            let mut m = [0.0f32; 3];
            for &j in &nb[i] {
                for k in 0..3 {
                    m[k] += prev[j][k];
                }
            }
            let inv = 1.0 / deg as f32;
            for k in 0..3 {
                let lap = m[k] * inv - prev[i][k];
                buf[i][k] = prev[i][k] + weight * lap;
            }
        }
    };

    for (round, (&radius, &iters)) in radii.iter().zip(&taubin_iters).enumerate() {
        if round > 0 {
            for (li, &idx) in index.iter().enumerate() {
                let p = posed[idx as usize];
                let d = delta[li];
                cur_posed[idx as usize] = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
            }
            for &idx in &index {
                cur_vn[idx as usize] = [0.0; 3];
            }
            for &t in &active_tris {
                let [a, b, c] = t.map(|i| cur_posed[i as usize]);
                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let f = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                for i in t {
                    if local_of[i as usize] != u32::MAX {
                        let s = &mut cur_vn[i as usize];
                        s[0] += f[0];
                        s[1] += f[1];
                        s[2] += f[2];
                    }
                }
            }
            for &idx in &index {
                let n = &mut cur_vn[idx as usize];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                *n = if l > 1e-12 {
                    [n[0] / l, n[1] / l, n[2] / l]
                } else {
                    [0.0, 0.0, 1.0]
                };
            }
        }
        let mut step = vec![[0.0f32; 3]; index.len()];
        for (li, &idx) in index.iter().enumerate() {
            let p = cur_posed[idx as usize];
            let n = cur_vn[idx as usize];
            let closest = grid.closest_hit_facing(p, radius, n, 0.35);
            if round == 0
                && let Some(hit) = closest
            {
                before_sum += f64::from(hit.dist);
                before_n += 1;
            }
            // On the coarse round, prefer a bidirectional normal-ray hit so sharp
            // protruding ridges (nose tip, lips, brows) advance straight toward
            // their apex rather than sliding sideways onto a flank.
            let target = if round == 0 {
                let neg_n = [-n[0], -n[1], -n[2]];
                let fwd = grid.ray_hit_facing(p, n, radius, n, 0.55);
                let bwd = grid.ray_hit_facing(p, neg_n, radius, n, 0.55);
                let ray = match (fwd, bwd) {
                    (Some(a), Some(b)) => Some(if a.2 <= b.2 { a } else { b }),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                match (ray, closest) {
                    (Some(r), Some(c)) if r.2 <= 2.2 * c.dist + 0.001 => Some(r.0),
                    (Some(r), None) => Some(r.0),
                    (_, Some(c)) => Some(c.point),
                    (None, None) => None,
                }
            } else {
                closest.map(|c| c.point)
            };
            if let Some(q) = target {
                step[li] = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
            }
        }
        for (d, s) in delta.iter_mut().zip(&step) {
            for k in 0..3 {
                d[k] += s[k];
            }
        }
        for _ in 0..iters {
            taubin_step(&mut delta, &nb, taubin_lambda);
            taubin_step(&mut delta, &nb, taubin_mu);
        }
        for d in &mut delta {
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if len > max_d {
                let s = max_d / len;
                *d = [d[0] * s, d[1] * s, d[2] * s];
            }
        }
    }
    let mut after_sum = 0.0f64;
    let mut after_n = 0usize;
    let mut offsets = Vec::with_capacity(index.len());
    for (li, &idx) in index.iter().enumerate() {
        let mut dv = delta[li];
        let len = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
        if len > max_d {
            let s = max_d / len;
            dv = [dv[0] * s, dv[1] * s, dv[2] * s];
        }
        let p = posed[idx as usize];
        let moved = [p[0] + dv[0], p[1] + dv[1], p[2] + dv[2]];
        if let Some(hit) = grid.closest_hit_facing(moved, max_d * 1.5, cur_vn[idx as usize], 0.35) {
            after_sum += f64::from(hit.dist);
            after_n += 1;
        }
        // Unpose through the blended linear skinning rotation.
        let b = &face_person.body;
        let mut m = DMat3::ZERO;
        for k in 0..4 {
            let wk = f64::from(b.weights[idx as usize][k]);
            if wk > 0.0 {
                let a = &mats[b.bones[idx as usize][k] as usize];
                m += DMat3::from_cols(
                    DVec3::new(f64::from(a[0][0]), f64::from(a[1][0]), f64::from(a[2][0])) * wk,
                    DVec3::new(f64::from(a[0][1]), f64::from(a[1][1]), f64::from(a[2][1])) * wk,
                    DVec3::new(f64::from(a[0][2]), f64::from(a[1][2]), f64::from(a[2][2])) * wk,
                );
            }
        }
        let rest_dv = if m.determinant().abs() > 1e-6 {
            (m.inverse() * d(dv)).as_vec3().to_array()
        } else {
            dv
        };
        offsets.push(rest_dv);
    }
    let before_mm = if before_n > 0 {
        (1000.0 * before_sum / before_n as f64) as f32
    } else {
        0.0
    };
    let after_mm = if after_n > 0 {
        (1000.0 * after_sum / after_n as f64) as f32
    } else {
        0.0
    };
    Ok((FaceWarp { index, offsets }, before_mm, after_mm))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_warp_bytes_round_trip() {
        let w = FaceWarp {
            index: vec![10, 42, 1000],
            offsets: vec![[0.0012, -0.0034, 0.0056], [0.0, 0.0, 0.0], [-0.01, 0.01, 0.0005]],
        };
        let back = FaceWarp::from_bytes(&w.to_bytes()).unwrap();
        assert_eq!(back.index, w.index);
        for (a, b) in w.offsets.iter().zip(&back.offsets) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-4);
            }
        }
        assert!(FaceWarp::from_bytes(b"bad").is_err());
    }

    #[test]
    fn likeness_with_face_warp_and_sidecars_apply_offsets() {
        let r = PersonRecipe::default();
        let base_p = Person::new(&r).unwrap();
        let base_like = Likeness {
            body: BodyPreset::from_text(&format!(
                "name = test\nsex = {}\nheight_m = {}\nmass_kg = {}\nbody_fat = {}\n",
                r.sex, r.height_m, base_p.mass_kg, r.body_fat
            )),
            face: Vec::new(),
            skin_tone: None,
            face_warp: None,
        };
        let idx = ScanFaces::builtin().identity.index[0];
        let warp = FaceWarp {
            index: vec![idx],
            offsets: vec![[0.0025, -0.0015, 0.0040]],
        };
        let unwarped = base_like.person(r.seed).unwrap();
        let warped = base_like.clone().with_face_warp(warp.clone()).person(r.seed).unwrap();
        for k in 0..3 {
            let diff = warped.body.rest_positions[idx as usize][k]
                - unwarped.body.rest_positions[idx as usize][k];
            assert!(
                (diff - warp.offsets[0][k]).abs() < 1e-5,
                "axis {k}: expected {}, got {diff}",
                warp.offsets[0][k]
            );
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("fp-facewarp-test-{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let stem = dir.join("subject.fpperson");
        std::fs::write(&stem, base_like.to_text()).unwrap();
        std::fs::write(stem.with_extension("fpfacewarp"), warp.to_bytes()).unwrap();
        let loaded = Likeness::load(&stem).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(loaded.face_warp.is_some());
        let loaded_p = loaded.person(r.seed).unwrap();
        for k in 0..3 {
            let diff = loaded_p.body.rest_positions[idx as usize][k]
                - unwarped.body.rest_positions[idx as usize][k];
            assert!((diff - warp.offsets[0][k]).abs() < 1.1e-4);
        }
    }

    #[test]
    fn iterative_taubin_face_warp_beats_single_laplacian_and_preserves_peaks() {
        use crate::body_fit::{Alignment, Profile};
        let r = PersonRecipe::woman(7, 1.68, 62.0);
        let person = Person::new(&r).unwrap();
        let pose = foreplay_anatomy::pose::PoseSpec::default();
        let mats = person.bone_matrices(&pose).unwrap();
        let base_posed = person.skin(&mats);
        let tris = person.triangles().to_vec();
        let index = &ScanFaces::builtin().identity.index;

        // Pick the foremost nose-tip vertex and a brow-ridge vertex on the face.
        let nose_idx = *index
            .iter()
            .max_by(|&&a, &&b| base_posed[a as usize][2].total_cmp(&base_posed[b as usize][2]))
            .unwrap();
        let nose_pos = base_posed[nose_idx as usize];
        let brow_idx = *index
            .iter()
            .filter(|&&i| {
                let p = base_posed[i as usize];
                p[1] > nose_pos[1] + 0.04 && p[1] < nose_pos[1] + 0.09
            })
            .max_by(|&&a, &&b| base_posed[a as usize][2].total_cmp(&base_posed[b as usize][2]))
            .unwrap();
        let brow_pos = base_posed[brow_idx as usize];

        let mut target_pos = base_posed.clone();
        let nose_bump = 0.008f32;
        let brow_bump = 0.006f32;
        let sigma_n = 0.014f32;
        let sigma_b = 0.016f32;
        for p in &mut target_pos {
            let dn2 = (p[0] - nose_pos[0]).powi(2)
                + (p[1] - nose_pos[1]).powi(2)
                + (p[2] - nose_pos[2]).powi(2);
            let db2 = (p[0] - brow_pos[0]).powi(2)
                + (p[1] - brow_pos[1]).powi(2)
                + (p[2] - brow_pos[2]).powi(2);
            p[2] += nose_bump * (-dn2 / (2.0 * sigma_n * sigma_n)).exp()
                + brow_bump * (-db2 / (2.0 * sigma_b * sigma_b)).exp();
        }

        let source = FitMesh {
            positions: target_pos.clone(),
            triangles: tris.clone(),
        };
        let body = BodyFit {
            source: source.clone(),
            fitted: FitMesh {
                positions: base_posed.clone(),
                triangles: tris.clone(),
            },
            preset: BodyPreset::from_text("name = synth\nsex = 0\nheight_m = 1.68\nmass_kg = 62\n"),
            pose: pose.clone(),
            shift: [0.0; 3],
            alignment: Alignment {
                up: "+Y".into(),
                facing: "+Z".into(),
                units_per_metre: 1.0,
                facing_from_feet: true,
            },
            source_profile: Profile::measure(&source.positions, &source.triangles),
            fitted_profile: Profile::measure(&base_posed, &tris),
            rms_cm: 0.0,
            start_rms_cm: 0.0,
            gaps: Vec::new(),
            at_limit: Vec::new(),
            builds: 0,
        };

        let max_d = 0.015f32;
        let (warp, before_mm, after_mm) = fit_face_warp(&body, &person, max_d).unwrap();
        let mut warped_person = person.clone();
        warp.apply(&mut warped_person).unwrap();
        let warped_posed = warped_person.skin(&mats);

        // Baseline: single nearest-point pass + 4 Laplacian blurs (previous behavior).
        let grid = TriGrid::new(&target_pos, &tris, 0.006);
        let mut vn = vec![[0.0f32; 3]; base_posed.len()];
        for t in &tris {
            let [a, b, c] = t.map(|i| base_posed[i as usize]);
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let f = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            for &i in t {
                for k in 0..3 {
                    vn[i as usize][k] += f[k];
                }
            }
        }
        for n in &mut vn {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
            *n = [n[0] / l, n[1] / l, n[2] / l];
        }
        let mut local_of = vec![u32::MAX; base_posed.len()];
        for (li, &idx) in index.iter().enumerate() {
            local_of[idx as usize] = li as u32;
        }
        let mut nb = vec![Vec::<usize>::new(); index.len()];
        for t in &tris {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (la, lb) = (local_of[a as usize], local_of[b as usize]);
                if la != u32::MAX && lb != u32::MAX {
                    if !nb[la as usize].contains(&(lb as usize)) {
                        nb[la as usize].push(lb as usize);
                    }
                    if !nb[lb as usize].contains(&(la as usize)) {
                        nb[lb as usize].push(la as usize);
                    }
                }
            }
        }
        let mut old_delta = vec![[0.0f32; 3]; index.len()];
        for (li, &idx) in index.iter().enumerate() {
            let p = base_posed[idx as usize];
            let n = vn[idx as usize];
            if let Some((q, fnrm, _)) = grid.closest(p, max_d) {
                let dot = n[0] * fnrm[0] + n[1] * fnrm[1] + n[2] * fnrm[2];
                if dot >= 0.35 {
                    old_delta[li] = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                }
            }
        }
        for _ in 0..4 {
            let prev = old_delta.clone();
            for i in 0..old_delta.len() {
                if nb[i].is_empty() {
                    continue;
                }
                let mut m = [0.0f32; 3];
                for &j in &nb[i] {
                    for k in 0..3 {
                        m[k] += prev[j][k];
                    }
                }
                let inv = 1.0 / nb[i].len() as f32;
                for k in 0..3 {
                    old_delta[i][k] = 0.65 * prev[i][k] + 0.35 * m[k] * inv;
                }
            }
        }

        let (mut old_sum, mut new_sum, mut n_eval) = (0.0f64, 0.0f64, 0usize);
        for (li, &idx) in index.iter().enumerate() {
            let p = base_posed[idx as usize];
            let op = [p[0] + old_delta[li][0], p[1] + old_delta[li][1], p[2] + old_delta[li][2]];
            let np = warped_posed[idx as usize];
            if let (Some((_, _, od)), Some((_, _, nd))) = (
                grid.closest(op, max_d * 1.5),
                grid.closest(np, max_d * 1.5),
            ) {
                old_sum += f64::from(od);
                new_sum += f64::from(nd);
                n_eval += 1;
            }
        }
        let old_mm = 1000.0 * old_sum / n_eval as f64;
        let new_mm = 1000.0 * new_sum / n_eval as f64;

        let mut old_posed = base_posed.clone();
        for (li, &idx) in index.iter().enumerate() {
            let p = base_posed[idx as usize];
            old_posed[idx as usize] = [
                p[0] + old_delta[li][0],
                p[1] + old_delta[li][1],
                p[2] + old_delta[li][2],
            ];
        }
        let old_grid = TriGrid::new(&old_posed, &tris, 0.006);
        let new_grid = TriGrid::new(&warped_posed, &tris, 0.006);
        let nose_rev_old = old_grid
            .closest(target_pos[nose_idx as usize], max_d)
            .map_or(f32::INFINITY, |h| h.2 * 1000.0);
        let nose_rev_new = new_grid
            .closest(target_pos[nose_idx as usize], max_d)
            .map_or(f32::INFINITY, |h| h.2 * 1000.0);
        let target_max_z = index
            .iter()
            .map(|&i| target_pos[i as usize][2])
            .fold(f32::NEG_INFINITY, f32::max);
        let old_max_z = index
            .iter()
            .map(|&i| old_posed[i as usize][2])
            .fold(f32::NEG_INFINITY, f32::max);
        let new_max_z = index
            .iter()
            .map(|&i| warped_posed[i as usize][2])
            .fold(f32::NEG_INFINITY, f32::max);
        let peak_z_err_old = (target_max_z - old_max_z).abs() * 1000.0;
        let peak_z_err_new = (target_max_z - new_max_z).abs() * 1000.0;

        let nose_err_old = (target_pos[nose_idx as usize][2]
            - old_posed[nose_idx as usize][2])
            .abs()
            * 1000.0;
        let nose_err_new =
            (target_pos[nose_idx as usize][2] - warped_posed[nose_idx as usize][2]).abs() * 1000.0;
        let brow_err_old = (target_pos[brow_idx as usize][2]
            - old_posed[brow_idx as usize][2])
            .abs()
            * 1000.0;
        let brow_err_new =
            (target_pos[brow_idx as usize][2] - warped_posed[brow_idx as usize][2]).abs() * 1000.0;

        eprintln!(
            "face_warp synthetic: before={before_mm:.3}mm old_lap={old_mm:.3}mm new_taubin={new_mm:.3}mm report_after={after_mm:.3}mm nose_dz=({nose_err_old:.3}->{nose_err_new:.3}mm) nose_rev=({nose_rev_old:.3}->{nose_rev_new:.3}mm) peak_z_err=({peak_z_err_old:.3}->{peak_z_err_new:.3}mm) brow_dz=({brow_err_old:.3}->{brow_err_new:.3}mm)"
        );
        assert!(after_mm < before_mm, "expected {after_mm} < {before_mm}");
        assert!(new_mm < old_mm, "expected Taubin {new_mm:.3} < single Laplacian {old_mm:.3}");
        assert!(
            nose_err_new < nose_err_old && nose_rev_new < nose_rev_old && nose_rev_new < 1.5,
            "nose peak did not converge: dz {nose_err_old:.3}->{nose_err_new:.3}mm rev {nose_rev_old:.3}->{nose_rev_new:.3}mm"
        );
        assert!(
            peak_z_err_new < peak_z_err_old && peak_z_err_new < 1.5,
            "nose apex height shrank: peak_z_err {peak_z_err_old:.3}->{peak_z_err_new:.3}mm"
        );
        assert!(
            brow_err_new < brow_err_old && brow_err_new < 2.0,
            "brow peak error did not improve: {brow_err_old:.3} -> {brow_err_new:.3} mm"
        );
    }

    #[test]
    fn fit_face_auto_aligns_rotated_head_yaw_25_pitch_neg15() {
        use crate::body_fit::{Alignment, Profile};

        let r = PersonRecipe::woman(11, 1.68, 60.0);
        let person = Person::new(&r).unwrap();
        let pose = foreplay_anatomy::pose::PoseSpec::default();
        let mats = person.bone_matrices(&pose).unwrap();
        let base_posed = person.skin(&mats);
        let tris = person.triangles().to_vec();
        let index = &ScanFaces::builtin().identity.index;

        // Build a standalone head mesh matching canonical Basis frame plus a
        // rotated Tripo/photogrammetry-style copy (+25° yaw, -15° pitch).
        let mut remap = vec![u32::MAX; base_posed.len()];
        let mut upright_pos = Vec::with_capacity(index.len());
        for (li, &vi) in index.iter().enumerate() {
            remap[vi as usize] = li as u32;
            upright_pos.push(base_posed[vi as usize]);
        }
        let head_tris: Vec<[u32; 3]> = tris
            .iter()
            .filter_map(|t| {
                let a = remap[t[0] as usize];
                let b = remap[t[1] as usize];
                let c = remap[t[2] as usize];
                if a != u32::MAX && b != u32::MAX && c != u32::MAX {
                    Some([a, b, c])
                } else {
                    None
                }
            })
            .collect();
        let center = upright_pos
            .iter()
            .fold(DVec3::ZERO, |acc, &p| acc + d(p))
            / upright_pos.len().max(1) as f64;
        let rot = DQuat::from_rotation_y(25.0f64.to_radians())
            * DQuat::from_rotation_x((-15.0f64).to_radians());
        let scale = 1.12f64;
        let shift = DVec3::new(0.18, -0.14, 0.23);
        let rotated_pos: Vec<[f32; 3]> = upright_pos
            .iter()
            .map(|&p| ((rot * (d(p) - center) * scale) + center + shift).as_vec3().to_array())
            .collect();
        let rotated_mesh = FitMesh {
            positions: rotated_pos.clone(),
            triangles: head_tris.clone(),
        };

        // Fail-before check: naive fit_at with the upright BodyFit start fails
        // or produces a badly misaligned face.
        let mean: Vec<DVec3> = index
            .iter()
            .map(|&i| d(Basis::builtin().base[i as usize]))
            .collect();
        let ours: Vec<DVec3> = index.iter().map(|&i| d(base_posed[i as usize])).collect();
        let upright_start = Place::between(&mean, &ours);
        let head = Head::new();
        let (naive_res_m, naive_cov) = initial_head_residual(&rotated_mesh, &head, upright_start);
        let naive_fit = fit_at(&rotated_mesh, upright_start, r.sex, &FaceOptions::default());
        assert!(
            naive_fit.is_err() || naive_fit.as_ref().is_ok_and(|f| f.after_mm > 5.0),
            "expected naive upright start to fail on +25/-15 deg rotated head: res={naive_res_m:.4}m cov={naive_cov:.3} fit={naive_fit:?}"
        );

        // Pass-after 1: automatic pre-alignment inside fit_face.
        let mut full_rotated_pos = base_posed.clone();
        let full_center = ours.iter().copied().sum::<DVec3>() / ours.len().max(1) as f64;
        for (i, p) in full_rotated_pos.iter_mut().enumerate() {
            if remap[i] != u32::MAX {
                *p = ((rot * (d(*p) - full_center)) + full_center)
                    .as_vec3()
                    .to_array();
            }
        }
        let body_rotated = BodyFit {
            source: FitMesh {
                positions: full_rotated_pos,
                triangles: tris.clone(),
            },
            fitted: FitMesh {
                positions: base_posed.clone(),
                triangles: tris.clone(),
            },
            preset: BodyPreset::from_text("name = synth\nsex = 0\nheight_m = 1.68\nmass_kg = 60\n"),
            pose: pose.clone(),
            shift: [0.0; 3],
            alignment: Alignment {
                up: "+Y".into(),
                facing: "+Z".into(),
                units_per_metre: 1.0,
                facing_from_feet: true,
            },
            source_profile: Profile::measure(&base_posed, &tris),
            fitted_profile: Profile::measure(&base_posed, &tris),
            rms_cm: 0.0,
            start_rms_cm: 0.0,
            gaps: Vec::new(),
            at_limit: Vec::new(),
            builds: 0,
        };
        let aligned_body_fit = fit_face(&body_rotated, &FaceOptions::default()).unwrap();

        // Pass-after 2: standalone fit_face_aligned on rotated + scaled + shifted head.
        let (standalone_fit, xf) =
            fit_face_aligned(&rotated_mesh, r.sex, &FaceOptions::default()).unwrap();
        eprintln!(
            "face_fit prealign (+25y/-15p): naive_res={:.2}mm naive_cov={naive_cov:.3} naive_ok={} body_auto_after={:.3}mm standalone_after={:.3}mm xf_res={:.2}mm size={:.3}",
            naive_res_m * 1000.0,
            naive_fit.is_ok(),
            aligned_body_fit.after_mm,
            standalone_fit.after_mm,
            xf.residual_m * 1000.0,
            standalone_fit.size,
        );
        assert!(
            xf.residual_m < 0.015,
            "head alignment residual too high: {:.4} m",
            xf.residual_m
        );
        assert!(
            aligned_body_fit.after_mm < 2.5,
            "fit_face auto-alignment residual too high: {:.3} mm",
            aligned_body_fit.after_mm
        );
        assert!(
            standalone_fit.after_mm < 2.5,
            "fit_face_aligned residual too high: {:.3} mm",
            standalone_fit.after_mm
        );
        assert!(
            (standalone_fit.size - scale as f32).abs() < 0.12,
            "expected recovered scale near {scale:.3}, got {:.3}",
            standalone_fit.size
        );
    }

    #[test]
    fn head_prealign_guards_coverage_collapse_and_oob_indices() {
        // Coverage collapse guard: high initial coverage must not be replaced
        // by a slightly lower residual pose with drastically collapsed coverage.
        assert!(!should_adopt_head_alignment(0.009, 0.85, 0.0085, 0.31));
        assert!(!should_adopt_head_alignment(0.009, 0.85, f64::INFINITY, 0.90));
        assert!(!should_adopt_head_alignment(f64::INFINITY, 0.0, 0.005, 0.29));
        // Valid recoveries are accepted.
        assert!(should_adopt_head_alignment(f64::INFINITY, 0.0, 0.006, 0.80));
        assert!(should_adopt_head_alignment(0.015, 0.70, 0.003, 0.65));

        // Malformed out-of-bounds triangle indices must not panic.
        let head = Head::new();
        let start = Place {
            size: 1.0,
            turn: DQuat::IDENTITY,
            at: DVec3::ZERO,
        };
        let p0 = head.mean[0].as_vec3().to_array();
        let bad_full = FitMesh {
            positions: vec![p0, [p0[0], p0[1] - 1.0, p0[2]], [p0[0] + 0.01, p0[1], p0[2]]],
            triangles: vec![[0, 2, 999], [1, 998, 2]],
        };
        let (res, cov) = initial_head_residual(&bad_full, &head, start);
        assert!(!res.is_finite() && cov == 0.0);
        let cropped = crop_head_mesh(&bad_full, start, &head);
        assert!(cropped.triangles.is_empty());
    }
}
