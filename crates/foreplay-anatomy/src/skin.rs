// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skin hull: multi-component closed ring-loft surfaces (torso, head+jaw,
//! neck, arms, hands+fingers, legs, feet+toes) with normals, proxy UVs and
//! per-vertex binding metadata (4-bone linear blend weights + barycentric
//! embedding into the coarse tet mesh from `fascia`).
//!
//! The skin is *not* a single watertight manifold: components overlap at
//! joints (as do the tissue cells). UVs are simple cylindrical/loft proxies;
//! UV seams are not duplicated. Both limitations are documented in the README.

use crate::AnatomyError;
use crate::fascia::TissueBuild;
use crate::math::*;
use crate::skeleton::{Metrics, SkeletonBuild, hand_layout, foot_layout, side_sign};
use crate::soa::{SIDE_LEFT, SIDE_RIGHT, SkinBinding};

struct Ring {
    center: V3,
    u: V3,
    v: V3,
    ru: f32,
    rv: f32,
    power: f32,
}

struct Comp {
    verts: Vec<V3>,
    tris: Vec<[u32; 3]>,
    uvs: Vec<[f32; 2]>,
}

fn se(angle: f32, r: f32, p: f32) -> (f32, f32) {
    let c = angle.cos();
    let s = angle.sin();
    let sc = if c < 0.0 { -1.0 } else { 1.0 };
    let ss = if s < 0.0 { -1.0 } else { 1.0 };
    (r * sc * c.abs().powf(p), r * ss * s.abs().powf(p))
}

/// Closed ring loft with UVs. Returns a component whose triangle winding is
/// already outward (positive signed volume).
fn loft(rings: &[Ring], segments: usize, cap_start: V3, cap_end: V3) -> Comp {
    assert!(rings.len() >= 2);
    let mut verts = Vec::new();
    let mut uvs = Vec::new();
    let nr = rings.len();
    for (i, ring) in rings.iter().enumerate() {
        for k in 0..segments {
            let theta = core::f32::consts::TAU * k as f32 / segments as f32;
            let (x, y) = se(theta, 1.0, ring.power);
            let p = add(ring.center, add(mul(ring.u, x * ring.ru), mul(ring.v, y * ring.rv)));
            verts.push(p);
            uvs.push([k as f32 / segments as f32, i as f32 / (nr - 1) as f32]);
        }
    }
    let c0 = verts.len() as u32;
    verts.push(cap_start);
    uvs.push([0.5, 0.0]);
    let c1 = verts.len() as u32;
    verts.push(cap_end);
    uvs.push([0.5, 1.0]);
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let idx = |i: usize, k: usize| -> u32 { (i * segments + (k % segments)) as u32 };
    for i in 0..nr - 1 {
        for k in 0..segments {
            let a = idx(i, k);
            let b = idx(i, k + 1);
            let c = idx(i + 1, k + 1);
            let d = idx(i + 1, k);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    for k in 0..segments {
        tris.push([c0, idx(0, k + 1), idx(0, k)]);
        tris.push([c1, idx(nr - 1, k), idx(nr - 1, k + 1)]);
    }
    let mut comp = Comp { verts, tris, uvs };
    if signed_volume(&comp.verts, &comp.tris) < 0.0 {
        for t in &mut comp.tris {
            t.swap(1, 2);
        }
    }
    comp
}

fn signed_volume(verts: &[V3], tris: &[[u32; 3]]) -> f64 {
    let mut v = 0.0f64;
    for t in tris {
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        v += (a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            - a[1] as f64 * (b[0] as f64 * c[2] as f64 - b[2] as f64 * c[0] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64))
            / 6.0;
    }
    v
}

fn ellipsoid(center: V3, radii: V3, lats_deg: &[f32], segments: usize) -> Comp {
    let mut rings = Vec::new();
    for lat in lats_deg {
        let l = lat.to_radians();
        rings.push(Ring {
            center: [center[0], center[1] + radii[1] * l.sin(), center[2]],
            u: [1.0, 0.0, 0.0],
            v: [0.0, 0.0, 1.0],
            ru: radii[0] * l.cos(),
            rv: radii[2] * l.cos(),
            power: 1.0,
        });
    }
    let bottom = [center[0], center[1] - radii[1], center[2]];
    let top = [center[0], center[1] + radii[1], center[2]];
    loft(&rings, segments, bottom, top)
}

fn ring_torso(m: &Metrics, y_frac: f32) -> Ring {
    let (rx, rz) = m.torso_profile(y_frac);
    Ring {
        center: m.spine_point(y_frac),
        u: [1.0, 0.0, 0.0],
        v: [0.0, 0.0, 1.0],
        ru: rx,
        rv: rz,
        power: 0.85,
    }
}

fn ring_y(center: V3, rx: f32, rz: f32, power: f32) -> Ring {
    Ring { center, u: [1.0, 0.0, 0.0], v: [0.0, 0.0, 1.0], ru: rx, rv: rz, power }
}
fn ring_x(center: V3, ry: f32, rz: f32, power: f32) -> Ring {
    Ring { center, u: [0.0, 1.0, 0.0], v: [0.0, 0.0, 1.0], ru: ry, rv: rz, power }
}
fn ring_z(center: V3, rx: f32, ry: f32, power: f32) -> Ring {
    Ring { center, u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0], ru: rx, rv: ry, power }
}

pub(crate) struct SkinBuild {
    pub rest_positions: Vec<[f32; 4]>,
    pub rest_normals: Vec<[f32; 4]>,
    pub rest_uv: Vec<[f32; 2]>,
    pub skin_triangles: Vec<[u32; 3]>,
    pub skin_bindings: Vec<SkinBinding>,
}

fn add_comp(all: &mut Vec<Comp>, c: Comp) {
    all.push(c);
}

pub(crate) fn build_skin(
    m: &Metrics,
    skel: &SkeletonBuild,
    tissue: &TissueBuild,
) -> Result<SkinBuild, AnatomyError> {
    let h = m.h;
    let g = m.limb_scale();
    let mut comps: Vec<Comp> = Vec::new();

    // Torso.
    {
        let yfs = [0.468f32, 0.505, 0.545, 0.585, 0.615, 0.655, 0.700, 0.745, 0.785, 0.812];
        let rings: Vec<Ring> = yfs.iter().map(|&y| ring_torso(m, y)).collect();
        let cb = [0.0, yfs[0] * h - 0.004 * h, rings[0].center[2]];
        let ct = [0.0, yfs[9] * h, rings[9].center[2]];
        add_comp(&mut comps, loft(&rings, 16, cb, ct));
    }
    // Head, jaw, neck.
    add_comp(
        &mut comps,
        ellipsoid(m.skull_center, m.skull_radii, &[-60.0, -35.0, -10.0, 15.0, 40.0, 65.0], 14),
    );
    add_comp(&mut comps, ellipsoid(m.jaw_center, m.jaw_radii, &[-55.0, 0.0, 55.0], 12));
    {
        let mut rings = Vec::new();
        for yf in [0.798f32, 0.830, 0.860, 0.888] {
            let y = yf * h;
            rings.push(ring_y(
                [0.0, y, m.spine_z(yf) + 0.012 * h],
                0.038 * h * g,
                0.040 * h * g,
                1.0,
            ));
        }
        let cb = rings[0].center;
        let ct = rings[3].center;
        add_comp(&mut comps, loft(&rings, 12, cb, ct));
    }

    // Limbs.
    for side in [SIDE_LEFT, SIDE_RIGHT] {
        let s = side_sign(side);

        // Arm (shoulder → wrist).
        {
            let u: [f32; 8] = [0.0, 0.10, 0.22, 0.45, 0.62, 0.72, 0.86, 1.0];
            let ry: [f32; 8] = [0.040, 0.041, 0.035, 0.028, 0.025, 0.028, 0.021, 0.016];
            let rz: [f32; 8] = [0.046, 0.047, 0.039, 0.032, 0.028, 0.031, 0.025, 0.022];
            let base = m.shoulder_joint(s);
            let wrist = m.wrist_center(s);
            let mut rings = Vec::new();
            for j in 0..8 {
                let cx = base[0] + (wrist[0] - base[0]) * u[j];
                rings.push(ring_x(
                    [cx, m.shoulder_y, m.arm_z()],
                    ry[j] * h * g,
                    rz[j] * h * g,
                    1.0,
                ));
            }
            let cb = rings[0].center;
            let ct = rings[7].center;
            add_comp(&mut comps, loft(&rings, 12, cb, ct));
        }

        // Hand palm + digits.
        {
            let hand = hand_layout(m, side);
            let wrist = hand.wrist;
            let ts = [0.0f32, 0.25, 0.50];
            let ry = [0.011f32, 0.012, 0.010];
            let rz = [0.030f32, 0.035, 0.031];
            let mut rings = Vec::new();
            for j in 0..3 {
                let c = add(wrist, [s * ts[j] * m.hand_len, 0.0, 0.0]);
                rings.push(ring_x(c, ry[j] * h * g, rz[j] * h * g, 0.9));
            }
            let cb = rings[0].center;
            let ct = rings[2].center;
            add_comp(&mut comps, loft(&rings, 8, cb, ct));

            for d in 0..5usize {
                let mcp = hand.digit_joints[d][0];
                let tip = hand.digit_joints[d][hand.digit_joint_count[d] - 1];
                let r = hand.digit_radius[d] * g;
                let mut rings = Vec::new();
                for t in [0.0f32, 0.45, 0.85, 1.0] {
                    let c = lerp(mcp, tip, t);
                    let rr = r * (1.0 - 0.22 * t);
                    rings.push(ring_x(c, rr, rr, 1.0));
                }
                let cb = rings[0].center;
                let ct = rings[3].center;
                add_comp(&mut comps, loft(&rings, 6, cb, ct));
            }
        }

        // Leg (hip → knee → ankle), with a single loft.
        {
            let y = [m.hip_y + 0.008 * h, m.hip_y - 0.035 * h, m.knee_y + 0.095 * h,
                     m.knee_y + 0.020 * h, m.knee_y, m.knee_y - 0.060 * h,
                     m.knee_y - 0.160 * h, m.ankle_y + 0.050 * h, m.ankle_y - 0.002 * h];
            let rx = [0.055f32, 0.055, 0.047, 0.039, 0.035, 0.036, 0.028, 0.020, 0.017];
            let rz = [0.062f32, 0.062, 0.054, 0.044, 0.038, 0.042, 0.033, 0.024, 0.022];
            let t = |yy: f32| -> f32 { ((m.hip_y - yy) / (m.hip_y - m.ankle_y)).clamp(0.0, 1.0) };
            let mut rings = Vec::new();
            for j in 0..9 {
                let cx = s * lerp_f(m.hip_x, m.ankle_x, t(y[j]));
                rings.push(ring_y([cx, y[j], 0.0], rx[j] * h * g, rz[j] * h * g, 1.0));
            }
            let cb = rings[0].center;
            let ct = rings[8].center;
            add_comp(&mut comps, loft(&rings, 12, cb, ct));
        }

        // Foot bulk + toes.
        {
            let zs = [-0.045f32, -0.020, 0.020, 0.060, 0.098];
            let cy = [0.030f32, 0.034, 0.034, 0.027, 0.018];
            let rx = [0.022f32, 0.028, 0.030, 0.034, 0.034];
            let ry = [0.026f32, 0.030, 0.028, 0.020, 0.014];
            let mut rings = Vec::new();
            for j in 0..5 {
                rings.push(ring_z(
                    [s * m.ankle_x, cy[j] * h, zs[j] * h],
                    rx[j] * h * g,
                    ry[j] * h * g,
                    0.85,
                ));
            }
            let cb = rings[0].center;
            let ct = rings[4].center;
            add_comp(&mut comps, loft(&rings, 10, cb, ct));

            let foot = foot_layout(m, side);
            for d in 0..5usize {
                let mtp = foot.toe_joints[d][0];
                let tip = foot.toe_joints[d][foot.toe_joint_count[d] - 1];
                let r = foot.toe_radius[d] * g;
                let mut rings = Vec::new();
                for t in [0.0f32, 0.55, 1.0] {
                    let c = lerp(mtp, tip, t);
                    let rr = r * (1.0 - 0.20 * t);
                    rings.push(ring_z(c, rr, rr, 1.0));
                }
                let cb = rings[0].center;
                let ct = rings[2].center;
                add_comp(&mut comps, loft(&rings, 6, cb, ct));
            }
        }
    }

    // Concatenate and build normals + triangles.
    let total_v: usize = comps.iter().map(|c| c.verts.len()).sum();
    let mut positions: Vec<V3> = Vec::with_capacity(total_v);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(total_v);
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for c in &comps {
        let base = positions.len() as u32;
        positions.extend_from_slice(&c.verts);
        uvs.extend_from_slice(&c.uvs);
        for t in &c.tris {
            tris.push([base + t[0], base + t[1], base + t[2]]);
        }
    }
    let mut normals = vec![[0.0f32; 3]; positions.len()];
    for t in &tris {
        let a = positions[t[0] as usize];
        let b = positions[t[1] as usize];
        let c = positions[t[2] as usize];
        let n = cross(sub(b, a), sub(c, a));
        for &i in t {
            normals[i as usize] = add(normals[i as usize], n);
        }
    }
    for n in &mut normals {
        *n = normalize_or(*n, [0.0, 1.0, 0.0]);
    }

    // --- Binding: 4 bone weights + barycentric tet embedding ---------------
    struct BoneSeg {
        a: V3,
        ab: V3,
        l2: f32,
    }
    let bone_segs: Vec<BoneSeg> = skel
        .bones
        .iter()
        .map(|b| {
            let a = from4(b.head);
            let ab = sub(from4(b.tail), a);
            let l2 = len_sq(ab).max(1e-12);
            BoneSeg { a, ab, l2 }
        })
        .collect();

    // Precompute per-tet AABBs, exact barycentric upper-bound reciprocals, per-group
    // cell AABBs, and a coarse 3D uniform grid over all tetrahedra.
    struct TetBox {
        min: V3,
        max: V3,
        inv_3span: V3,
    }
    let tet_count = tissue.tetrahedra.len();
    let mut tet_boxes: Vec<TetBox> = Vec::with_capacity(tet_count);
    let mut g_min = [f32::INFINITY; 3];
    let mut g_max = [f32::NEG_INFINITY; 3];
    let group_count = tissue.tissue_group_names.len().max(1);
    let mut cell_mins = vec![[f32::INFINITY; 3]; group_count];
    let mut cell_maxs = vec![[f32::NEG_INFINITY; 3]; group_count];
    let mut cell_tets: Vec<Vec<u32>> = vec![Vec::new(); group_count];

    for (ti, t) in tissue.tetrahedra.iter().enumerate() {
        let mut tmin = [f32::INFINITY; 3];
        let mut tmax = [f32::NEG_INFINITY; 3];
        for &vi in t {
            let q = tissue.tet_positions[vi as usize];
            for c in 0..3 {
                if q[c] < tmin[c] {
                    tmin[c] = q[c];
                }
                if q[c] > tmax[c] {
                    tmax[c] = q[c];
                }
            }
        }
        for c in 0..3 {
            if tmin[c] < g_min[c] {
                g_min[c] = tmin[c];
            }
            if tmax[c] > g_max[c] {
                g_max[c] = tmax[c];
            }
        }
        let g = (tissue.tet_groups[ti] as usize).min(group_count - 1);
        for c in 0..3 {
            if tmin[c] < cell_mins[g][c] {
                cell_mins[g][c] = tmin[c];
            }
            if tmax[c] > cell_maxs[g][c] {
                cell_maxs[g][c] = tmax[c];
            }
        }
        cell_tets[g].push(ti as u32);
        let inv_3span = [
            1.0 / (3.0 * (tmax[0] - tmin[0]).max(1e-9)),
            1.0 / (3.0 * (tmax[1] - tmin[1]).max(1e-9)),
            1.0 / (3.0 * (tmax[2] - tmin[2]).max(1e-9)),
        ];
        tet_boxes.push(TetBox {
            min: tmin,
            max: tmax,
            inv_3span,
        });
    }

    let cell_inv_3span: Vec<V3> = (0..group_count)
        .map(|g| {
            [
                1.0 / (3.0 * (cell_maxs[g][0] - cell_mins[g][0]).max(1e-9)),
                1.0 / (3.0 * (cell_maxs[g][1] - cell_mins[g][1]).max(1e-9)),
                1.0 / (3.0 * (cell_maxs[g][2] - cell_mins[g][2]).max(1e-9)),
            ]
        })
        .collect();

    // Coarse 3D uniform grid (12 x 24 x 12) stored as contiguous CSR offsets + tet indices.
    const GX: usize = 12;
    const GY: usize = 24;
    const GZ: usize = 12;
    const GRID_CELLS: usize = GX * GY * GZ;
    let pad = 1e-4_f32;
    let grid_origin = [g_min[0] - pad, g_min[1] - pad, g_min[2] - pad];
    let grid_inv_cell = [
        GX as f32 / (g_max[0] - g_min[0] + 2.0 * pad).max(1e-6),
        GY as f32 / (g_max[1] - g_min[1] + 2.0 * pad).max(1e-6),
        GZ as f32 / (g_max[2] - g_min[2] + 2.0 * pad).max(1e-6),
    ];
    let cell_coord = |v: f32, origin: f32, inv: f32, limit: usize| -> usize {
        let f = (v - origin) * inv;
        if f <= 0.0 {
            0
        } else {
            (f as usize).min(limit - 1)
        }
    };
    let mut grid_counts = vec![0u32; GRID_CELLS];
    for tb in &tet_boxes {
        let x0 = cell_coord(tb.min[0] - 1e-5, grid_origin[0], grid_inv_cell[0], GX);
        let x1 = cell_coord(tb.max[0] + 1e-5, grid_origin[0], grid_inv_cell[0], GX);
        let y0 = cell_coord(tb.min[1] - 1e-5, grid_origin[1], grid_inv_cell[1], GY);
        let y1 = cell_coord(tb.max[1] + 1e-5, grid_origin[1], grid_inv_cell[1], GY);
        let z0 = cell_coord(tb.min[2] - 1e-5, grid_origin[2], grid_inv_cell[2], GZ);
        let z1 = cell_coord(tb.max[2] + 1e-5, grid_origin[2], grid_inv_cell[2], GZ);
        for iz in z0..=z1 {
            let z_off = iz * GY * GX;
            for iy in y0..=y1 {
                let yz_off = z_off + iy * GX;
                for ix in x0..=x1 {
                    grid_counts[yz_off + ix] += 1;
                }
            }
        }
    }
    let mut grid_offsets = vec![0u32; GRID_CELLS + 1];
    let mut total_entries = 0u32;
    for i in 0..GRID_CELLS {
        grid_offsets[i] = total_entries;
        total_entries += grid_counts[i];
    }
    grid_offsets[GRID_CELLS] = total_entries;
    let mut grid_cursor = grid_offsets[..GRID_CELLS].to_vec();
    let mut grid_tets = vec![0u32; total_entries as usize];
    for (ti, tb) in tet_boxes.iter().enumerate() {
        let x0 = cell_coord(tb.min[0] - 1e-5, grid_origin[0], grid_inv_cell[0], GX);
        let x1 = cell_coord(tb.max[0] + 1e-5, grid_origin[0], grid_inv_cell[0], GX);
        let y0 = cell_coord(tb.min[1] - 1e-5, grid_origin[1], grid_inv_cell[1], GY);
        let y1 = cell_coord(tb.max[1] + 1e-5, grid_origin[1], grid_inv_cell[1], GY);
        let z0 = cell_coord(tb.min[2] - 1e-5, grid_origin[2], grid_inv_cell[2], GZ);
        let z1 = cell_coord(tb.max[2] + 1e-5, grid_origin[2], grid_inv_cell[2], GZ);
        let ti_u32 = ti as u32;
        for iz in z0..=z1 {
            let z_off = iz * GY * GX;
            for iy in y0..=y1 {
                let yz_off = z_off + iy * GX;
                for ix in x0..=x1 {
                    let cidx = yz_off + ix;
                    let slot = grid_cursor[cidx] as usize;
                    grid_tets[slot] = ti_u32;
                    grid_cursor[cidx] += 1;
                }
            }
        }
    }

    let eps = 0.02 * h;
    let mut bindings: Vec<SkinBinding> = Vec::with_capacity(positions.len());
    let mut cell_order: Vec<(f32, usize)> = Vec::with_capacity(group_count);

    #[inline]
    fn aabb_bary_upper_bound(p: V3, min: V3, max: V3, inv_3span: V3) -> f32 {
        let dx = (min[0] - p[0]).max(p[0] - max[0]).max(0.0);
        let dy = (min[1] - p[1]).max(p[1] - max[1]).max(0.0);
        let dz = (min[2] - p[2]).max(p[2] - max[2]).max(0.0);
        if dx == 0.0 && dy == 0.0 && dz == 0.0 {
            1.0
        } else {
            -(dx * inv_3span[0])
                .max(dy * inv_3span[1])
                .max(dz * inv_3span[2])
        }
    }

    for &p in &positions {
        // Closest 4 bones: reject non-candidates by squared distance (zero `sqrt`),
        // only taking `sqrt` on the rare improving candidates so f32 tie-breaking is bit-exact.
        let mut best: [(f32, u32); 4] = [(f32::INFINITY, 0); 4];
        let mut best_d2: [f32; 4] = [f32::INFINITY; 4];
        let mut worst = 0usize;
        let mut worst_d2 = f32::INFINITY;
        for (bi, seg) in bone_segs.iter().enumerate() {
            let ap = sub(p, seg.a);
            let t = (dot(ap, seg.ab) / seg.l2).clamp(0.0, 1.0);
            let c = add(seg.a, mul(seg.ab, t));
            let d2 = len_sq(sub(p, c));
            if d2 < worst_d2 {
                let d = d2.sqrt();
                if d < best[worst].0 {
                    best[worst] = (d, bi as u32);
                    best_d2[worst] = d2;
                    let mut nw = 0usize;
                    let mut nw_d = best[0].0;
                    for (k, &(kd, _)) in best.iter().enumerate().skip(1) {
                        if kd > nw_d {
                            nw = k;
                            nw_d = kd;
                        }
                    }
                    worst = nw;
                    worst_d2 = best_d2[nw];
                }
            }
        }
        best.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
        let mut weights = [0.0f32; 4];
        let mut bones = [0u32; 4];
        let mut sum = 0.0f32;
        for k in 0..4 {
            bones[k] = best[k].1;
            let w = 1.0 / (best[k].0 + eps).powi(3);
            weights[k] = w;
            sum += w;
        }
        for w in &mut weights {
            *w /= sum;
        }
        // adjust the largest weight so the f32 lanes sum to exactly 1.
        let ssum: f32 = weights.iter().sum();
        weights[0] += 1.0 - ssum;

        // Best tet (maximise the minimum barycentric coordinate).
        let mut best_tet = 0u32;
        let mut best_min = f32::NEG_INFINITY;
        let mut best_bary = [0.0f32; 4];

        // Phase 1: probe coarse spatial grid cell for containing tets (m >= 0.0).
        if p[0] >= grid_origin[0]
            && p[0] <= g_max[0] + pad
            && p[1] >= grid_origin[1]
            && p[1] <= g_max[1] + pad
            && p[2] >= grid_origin[2]
            && p[2] <= g_max[2] + pad
        {
            let ix = cell_coord(p[0], grid_origin[0], grid_inv_cell[0], GX);
            let iy = cell_coord(p[1], grid_origin[1], grid_inv_cell[1], GY);
            let iz = cell_coord(p[2], grid_origin[2], grid_inv_cell[2], GZ);
            let cidx = (iz * GY + iy) * GX + ix;
            let start = grid_offsets[cidx] as usize;
            let end = grid_offsets[cidx + 1] as usize;
            for &ti_u32 in &grid_tets[start..end] {
                let ti = ti_u32 as usize;
                let tb = &tet_boxes[ti];
                if p[0] < tb.min[0] - 1e-5
                    || p[0] > tb.max[0] + 1e-5
                    || p[1] < tb.min[1] - 1e-5
                    || p[1] > tb.max[1] + 1e-5
                    || p[2] < tb.min[2] - 1e-5
                    || p[2] > tb.max[2] + 1e-5
                {
                    continue;
                }
                let inv = &tissue.tet_inv_rest[ti];
                let l1 = inv[0] * p[0] + inv[1] * p[1] + inv[2] * p[2] + inv[3];
                let l2 = inv[4] * p[0] + inv[5] * p[1] + inv[6] * p[2] + inv[7];
                let l3 = inv[8] * p[0] + inv[9] * p[1] + inv[10] * p[2] + inv[11];
                let l0 = 1.0 - l1 - l2 - l3;
                let m = l0.min(l1).min(l2).min(l3);
                if m > best_min || (m == best_min && ti_u32 < best_tet) {
                    best_min = m;
                    best_tet = ti_u32;
                    best_bary = [l0, l1, l2, l3];
                }
            }
        }

        // Phase 2: if not contained in any grid-cell tet, search tissue cells in
        // descending exact barycentric upper-bound order with cell + tet AABB pruning.
        if best_min < 0.0 {
            cell_order.clear();
            for g in 0..group_count {
                if cell_tets[g].is_empty() {
                    continue;
                }
                let ub = aabb_bary_upper_bound(p, cell_mins[g], cell_maxs[g], cell_inv_3span[g]);
                cell_order.push((ub, g));
            }
            cell_order.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });

            for &(cell_ub, g) in &cell_order {
                if cell_ub < best_min - 1e-4 {
                    break;
                }
                for &ti_u32 in &cell_tets[g] {
                    let ti = ti_u32 as usize;
                    let tb = &tet_boxes[ti];
                    let tet_ub = aabb_bary_upper_bound(p, tb.min, tb.max, tb.inv_3span);
                    if tet_ub < best_min - 1e-4 {
                        continue;
                    }
                    let inv = &tissue.tet_inv_rest[ti];
                    let l1 = inv[0] * p[0] + inv[1] * p[1] + inv[2] * p[2] + inv[3];
                    let l2 = inv[4] * p[0] + inv[5] * p[1] + inv[6] * p[2] + inv[7];
                    let l3 = inv[8] * p[0] + inv[9] * p[1] + inv[10] * p[2] + inv[11];
                    let l0 = 1.0 - l1 - l2 - l3;
                    let m = l0.min(l1).min(l2).min(l3);
                    if m > best_min || (m == best_min && ti_u32 < best_tet) {
                        best_min = m;
                        best_tet = ti_u32;
                        best_bary = [l0, l1, l2, l3];
                    }
                }
            }
        }

        // Best-tet bary is the affine inverse; renormalise tiny f32 drift.
        let bsum: f32 = best_bary.iter().sum();
        if bsum.abs() > 0.0 {
            for v in &mut best_bary {
                *v /= bsum;
            }
        }
        bindings.push(SkinBinding {
            bones,
            weights,
            tet: best_tet,
            _reserved: [0; 3],
            bary: best_bary,
        });
    }

    Ok(SkinBuild {
        rest_positions: positions.iter().map(|p| to4(*p)).collect(),
        rest_normals: normals.iter().map(|n| [n[0], n[1], n[2], 0.0]).collect(),
        rest_uv: uvs,
        skin_triangles: tris,
        skin_bindings: bindings,
    })
}

/// Utility used by validation/tests: fraction of skin vertices whose chosen
/// tet barycentric weights are all non-negative.
pub fn skin_containment_fraction(asset: &crate::AnatomyAsset) -> f32 {
    let b = asset.skin_bindings();
    if b.is_empty() {
        return 0.0;
    }
    let inside = b.iter().filter(|s| s.bary.iter().all(|w| *w >= -1e-5)).count();
    inside as f32 / b.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dna::AnatomyDna;
    use crate::fascia::build_tissue;
    use crate::skeleton::{Metrics, build_skeleton};

    #[test]
    fn skin_binding_matches_bruteforce_reference() {
        for preset in crate::dna::MorphPreset::ALL {
            let dna = AnatomyDna::from_preset(preset);
            let m = Metrics::new(&dna);
            let skel = build_skeleton(&m).unwrap();
            let tissue = build_tissue(&m, &skel, &dna).unwrap();
            let opt = build_skin(&m, &skel, &tissue).unwrap();

            let eps = 0.02 * m.h;
            let bone_a: Vec<V3> = skel.bones.iter().map(|b| from4(b.head)).collect();
            let bone_b: Vec<V3> = skel.bones.iter().map(|b| from4(b.tail)).collect();
            let mut bone_diffs = 0usize;
            let mut tet_diffs = 0usize;
            let mut max_bary_err = 0.0f32;
            let mut max_w_err = 0.0f32;

            for (vi, p4) in opt.rest_positions.iter().enumerate() {
                let p = from4(*p4);
                let mut best: [(f32, u32); 4] = [(f32::INFINITY, 0); 4];
                for bi in 0..skel.bones.len() {
                    let a = bone_a[bi];
                    let b = bone_b[bi];
                    let ab = sub(b, a);
                    let l2 = len_sq(ab).max(1e-12);
                    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
                    let c = add(a, mul(ab, t));
                    let d = dist(p, c);
                    let mut worst = 0usize;
                    for k in 0..4 {
                        if best[k].0 > best[worst].0 {
                            worst = k;
                        }
                    }
                    if d < best[worst].0 {
                        best[worst] = (d, bi as u32);
                    }
                }
                best.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
                let mut weights = [0.0f32; 4];
                let mut bones = [0u32; 4];
                let mut sum = 0.0f32;
                for k in 0..4 {
                    bones[k] = best[k].1;
                    let w = 1.0 / (best[k].0 + eps).powi(3);
                    weights[k] = w;
                    sum += w;
                }
                for w in &mut weights {
                    *w /= sum;
                }
                let ssum: f32 = weights.iter().sum();
                weights[0] += 1.0 - ssum;

                let got = &opt.skin_bindings[vi];
                if got.bones != bones || got.weights != weights {
                    bone_diffs += 1;
                    for (g, r) in got.weights.iter().zip(weights.iter()) {
                        max_w_err = max_w_err.max((g - r).abs());
                    }
                    if bone_diffs <= 3 {
                        eprintln!("BONE_DIFF preset={preset:?} vi={vi} ref=({bones:?},{weights:?}) got=({:?},{:?})", got.bones, got.weights);
                    }
                }

                let mut best_tet = 0u32;
                let mut best_min = f32::NEG_INFINITY;
                let mut best_bary = [0.0f32; 4];
                for ti in 0..tissue.tetrahedra.len() {
                    let inv = &tissue.tet_inv_rest[ti];
                    let l1 = inv[0] * p[0] + inv[1] * p[1] + inv[2] * p[2] + inv[3];
                    let l2 = inv[4] * p[0] + inv[5] * p[1] + inv[6] * p[2] + inv[7];
                    let l3 = inv[8] * p[0] + inv[9] * p[1] + inv[10] * p[2] + inv[11];
                    let l0 = 1.0 - l1 - l2 - l3;
                    let mm = l0.min(l1).min(l2).min(l3);
                    if mm > best_min {
                        best_min = mm;
                        best_tet = ti as u32;
                        best_bary = [l0, l1, l2, l3];
                    }
                }
                let bsum: f32 = best_bary.iter().sum();
                if bsum.abs() > 0.0 {
                    for v in &mut best_bary {
                        *v /= bsum;
                    }
                }
                if got.tet != best_tet || got.bary != best_bary {
                    tet_diffs += 1;
                    for (g, r) in got.bary.iter().zip(best_bary.iter()) {
                        max_bary_err = max_bary_err.max((g - r).abs());
                    }
                    if tet_diffs <= 5 {
                        eprintln!("TET_DIFF preset={preset:?} vi={vi} ref=(tet={best_tet}, m={best_min:.6}, bary={best_bary:?}) got=(tet={}, bary={:?})", got.tet, got.bary);
                    }
                }
            }
            eprintln!("PARITY_SUMMARY preset={preset:?} bone_diffs={bone_diffs} max_w_err={max_w_err:.3e} tet_diffs={tet_diffs} max_bary_err={max_bary_err:.3e}");
            assert_eq!(bone_diffs, 0, "bone bindings diverged on {preset:?}");
            assert_eq!(tet_diffs, 0, "tet bindings diverged on {preset:?}");
        }
    }
}
