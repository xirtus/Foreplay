// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Adult external pelvic anatomy for [`crate::Person`].
//!
//! `foreplay-people`'s MHR scan body is sex-neutral at the pubic region: it
//! has no penis, scrotum, labia, clitoral hood or vestibule. This module grows
//! a small, clean-room procedural layer from the fitted skeleton and the
//! measured pelvis surface:
//!
//! * the frame is taken from the Genny pubic bones and from the person's own
//!   anterior pelvic skin (ray-cast against the rest mesh), never from a
//!   fixed screen-space position or an imported asset;
//! * every generated vertex is bound to the host skin triangles it was
//!   grown from (barycentric point plus an offset in the triangle's frame),
//!   so it scales with the body, follows pose and linear-blend skinning;
//! * all dimensions are proportional to standing height, with body fat
//!   modulating the mons and labial soft tissue; a seeded variation gives
//!   individuals slightly different proportions (left scrotal lobe lower,
//!   labial prominence, shaft girth/length) without breaking the mean;
//! * colours come from the host vertex under each generated vertex (so a
//!   dressed `Person` stays dressed) with a multiplicative mucosal tint on
//!   the glans, meatus, inner labia and vestibule.
//!
//! The geometry is a neutral resting adult shape. There are no helper rigs,
//! no shape-key assets, no textures and no imported vertices: every number
//! below is an original design parameter described in
//! `docs/people/pelvic-anatomy.md`. It is closed-form, deterministic and is
//! generated at `Person::new` time (not shipped as data).
//!
//! Deliberately not modelled: a vaginal canal, an anal canal, erections or
//! other state changes, and secondary motion. The vestibule is a surface
//! recess between the labia, not an opening through the body.

use crate::person::{PersonRecipe, Rng};
use foreplay_anatomy::pose::bone_index;
use foreplay_anatomy::AnatomyAsset;

/// Which adult form the layer has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PelvicForm {
    /// Mons pubis, labia majora and minora, clitoral hood and glans, vestibule.
    Female,
    /// Penis with glans and urethral meatus, scrotum with two testicular lobes.
    Male,
}

/// How a generated vertex rides the host skin.
#[derive(Clone, Copy, Debug)]
struct Bind {
    /// Host triangle (index into [`crate::basis::Basis::triangles`]).
    tri: u32,
    /// Barycentric coordinates of the anchor point on that triangle.
    bary: [f32; 3],
    /// Offset from the anchor in the triangle's rest frame: along the a→b
    /// edge, across it in the triangle plane, and along its normal.
    local: [f32; 3],
    /// Squared rest area of the triangle, for pose-consistent scaling.
    rest_area2: f32,
}

/// The generated external pelvic layer for one person.
///
/// Coordinates are metres in Genny's rest T-pose space: +Y up, +Z front,
/// +X the person's left, feet at y = 0.
#[derive(Clone, Debug)]
pub struct PelvicAnatomy {
    pub form: PelvicForm,
    /// Generated vertex positions at rest, before any pose.
    pub rest_positions: Vec<[f32; 3]>,
    /// Generated triangles (indices into `rest_positions`).
    pub triangles: Vec<[u32; 3]>,
    bind: Vec<Bind>,
    /// Host body vertex each generated vertex takes its colour and UV from.
    anchor: Vec<u32>,
    /// Multiplicative skin-colour tint per generated vertex.
    tint: Vec<[f32; 3]>,
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
fn unit(a: [f32; 3]) -> [f32; 3] {
    mul(a, 1.0 / length(a).max(1e-20))
}

/// Gaussian bell: 1 at 0, ~0.37 at `x == sigma`.
#[inline]
fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0 below `lo`, 1 between `a` and `b`, 0 above `hi` (smooth edges).
fn band(x: f32, lo: f32, a: f32, b: f32, hi: f32) -> f32 {
    smoothstep(lo, a, x) * (1.0 - smoothstep(b, hi, x))
}

fn rest_area2(verts: &[[f32; 3]], t: [u32; 3]) -> f32 {
    let a = verts[t[0] as usize];
    let b = verts[t[1] as usize];
    let c = verts[t[2] as usize];
    length(cross(sub(b, a), sub(c, a)))
}

#[derive(Clone, Copy)]
struct Hit {
    tri: u32,
    bary: [f32; 3],
    point: [f32; 3],
    normal: [f32; 3],
}

/// Triangles whose centroid lies in the anterior pelvic window.
fn front_candidates(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    xmax: f32,
    ymin: f32,
    ymax: f32,
) -> Vec<u32> {
    let mut out = Vec::new();
    for (ti, t) in tris.iter().enumerate() {
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let cx = (a[0] + b[0] + c[0]) / 3.0;
        let cy = (a[1] + b[1] + c[1]) / 3.0;
        let cz = (a[2] + b[2] + c[2]) / 3.0;
        if cz > 0.0 && cx.abs() < xmax && cy > ymin && cy < ymax {
            out.push(ti as u32);
        }
    }
    out
}

/// First front-facing skin triangle under the ray `(x, y, +∞) -> -Z`.
fn cast_front(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    cand: &[u32],
    x: f32,
    y: f32,
    zstart: f32,
) -> Option<Hit> {
    let o = [x, y, zstart];
    let d = [0.0, 0.0, -1.0];
    let mut best: Option<(f32, u32, [f32; 3])> = None;
    for &ti in cand {
        let t = tris[ti as usize];
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let pv = cross(d, e2);
        let det = dot(e1, pv);
        if det.abs() < 1e-14 {
            continue;
        }
        let inv = 1.0 / det;
        let tv = sub(o, a);
        let u = dot(tv, pv) * inv;
        if !(-1e-5..=1.0 + 1e-5).contains(&u) {
            continue;
        }
        let qv = cross(tv, e1);
        let v = dot(d, qv) * inv;
        if v < -1e-5 || u + v > 1.0 + 1e-5 {
            continue;
        }
        let dist = dot(e2, qv) * inv;
        if dist <= 0.0 {
            continue;
        }
        let n = cross(e1, e2);
        let nl = length(n);
        if nl < 1e-14 || n[2] <= 0.0 {
            continue;
        }
        if best.is_none_or(|(bd, _, _)| dist < bd) {
            best = Some((dist, ti, [1.0 - u - v, u, v]));
        }
    }
    best.map(|(dist, ti, bary)| {
        let t = tris[ti as usize];
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let normal = unit(cross(sub(b, a), sub(c, a)));
        Hit {
            tri: ti,
            bary,
            point: add(o, mul(d, dist)),
            normal,
        }
    })
}

impl PelvicAnatomy {
    /// Grow the layer for one body.
    ///
    /// `height` is the rest body height in metres (`Person::rest_height`).
    pub fn build(
        body: &foreplay_anatomy::rigged::GennyBody,
        anatomy: &AnatomyAsset,
        recipe: &PersonRecipe,
        height: f32,
    ) -> Self {
        let verts = &body.rest_positions;
        let tris = &body.triangles;
        let h = height.max(0.5);
        let male = recipe.sex >= 0.5;
        // Pubic symphysis height: midpoint of the two pubis tail points.
        let bone = |name: &str| {
            bone_index(anatomy, name)
                .map(|i| anatomy.bones()[i])
                .unwrap_or_default()
        };
        let pl = bone("pubis.L");
        let pr = bone("pubis.R");
        let y_pubis = 0.5 * (pl.tail[1] + pr.tail[1]);
        let y_pubis = if y_pubis > 0.0 { y_pubis } else { 0.506 * h };
        if male {
            Self::male(verts, tris, y_pubis, h, recipe)
        } else {
            Self::female(verts, tris, y_pubis, h, recipe)
        }
    }

    /// Posed positions and smooth normals for posed host skin.
    ///
    /// The skin is in [`crate::basis::Basis`] vertex order (the same slice
    /// [`crate::Person::mesh`] receives).
    #[must_use]
    pub fn place(&self, skin: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let tris = &crate::basis::Basis::builtin().triangles;
        let mut out = Vec::with_capacity(self.rest_positions.len());
        for b in &self.bind {
            let t = tris[b.tri as usize];
            let a = skin[t[0] as usize];
            let bb = skin[t[1] as usize];
            let c = skin[t[2] as usize];
            let e = sub(bb, a);
            let f = sub(c, a);
            let nn = cross(e, f);
            let area2 = length(nn);
            let n = if area2 > 1e-16 {
                mul(nn, 1.0 / area2)
            } else {
                [0.0, 0.0, 1.0]
            };
            let e1 = unit(e);
            let e2 = cross(n, e1);
            let base = add(
                add(mul(a, b.bary[0]), mul(bb, b.bary[1])),
                mul(c, b.bary[2]),
            );
            // Grow the triangle frame with the skin: uniform stretch changes
            // area by k^2, so the generated offsets follow it by k.
            let s = (area2 / b.rest_area2.max(1e-12)).sqrt().clamp(0.25, 4.0);
            let mut p = base;
            for k in 0..3 {
                p[k] += s * (b.local[0] * e1[k] + b.local[1] * e2[k] + b.local[2] * n[k]);
            }
            out.push(p);
        }
        let mut nrm = vec![[0.0f32; 3]; out.len()];
        for t in &self.triangles {
            let a = out[t[0] as usize];
            let b = out[t[1] as usize];
            let c = out[t[2] as usize];
            let f = cross(sub(b, a), sub(c, a));
            for &i in t {
                for k in 0..3 {
                    nrm[i as usize][k] += f[k];
                }
            }
        }
        for n in &mut nrm {
            let l = length(*n);
            *n = if l > 1e-16 {
                mul(*n, 1.0 / l)
            } else {
                [0.0, 0.0, 1.0]
            };
        }
        (out, nrm)
    }

    /// Host-vertex anchor whose colour and UV a generated vertex takes.
    #[must_use]
    pub fn anchor_vertex(&self, i: usize) -> u32 {
        self.anchor[i]
    }

    /// Multiplicative colour tint of a generated vertex.
    #[must_use]
    pub fn tint(&self, i: usize) -> [f32; 3] {
        self.tint[i]
    }

    /// Number of generated vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.rest_positions.len()
    }

    /// Number of generated triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

// ---------------------------------------------------------------------------
// Female: a ray-projected height field over the anterior pelvic skin.
// ---------------------------------------------------------------------------

struct Layer {
    rest_positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    bind: Vec<Bind>,
    anchor: Vec<u32>,
    tint: Vec<[f32; 3]>,
}

impl Layer {
    fn new() -> Self {
        Layer {
            rest_positions: Vec::new(),
            triangles: Vec::new(),
            bind: Vec::new(),
            anchor: Vec::new(),
            tint: Vec::new(),
        }
    }
    fn vertex(&mut self, p: [f32; 3], bind: Bind, anchor: u32, tint: [f32; 3]) -> u32 {
        let i = self.rest_positions.len() as u32;
        self.rest_positions.push(p);
        self.bind.push(bind);
        self.anchor.push(anchor);
        self.tint.push(tint);
        i
    }
    fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.triangles.push([a, b, c]);
    }
}

impl PelvicAnatomy {
    fn female(
        verts: &[[f32; 3]],
        tris: &[[u32; 3]],
        y_pubis: f32,
        h: f32,
        recipe: &PersonRecipe,
    ) -> Self {
        let bf = recipe.body_fat.clamp(0.05, 0.50);
        let mut rng = Rng::new(recipe.seed ^ 0x51A7_0EAF_5EED);
        let lab_var = 0.88 + 0.24 * rng.uniform();
        let min_var = 0.78 + 0.44 * rng.uniform();
        let hood_var = 0.85 + 0.30 * rng.uniform();

        let half_w = 0.0215 * h;
        let y_top = y_pubis + 0.030 * h;
        // Every grid point must hit anterior skin. Start at the designed
        // perineal edge and lift the bottom edge if a crotch gap misses.
        const NX: usize = 49;
        const NY: usize = 61;
        let mut y_bot = y_pubis - 0.028 * h;
        let mut hits: Vec<Option<Hit>> = Vec::new();
        for attempt in 0..20 {
            if attempt > 0 {
                y_bot += 0.0012 * h;
            }
            let cand = front_candidates(
                verts,
                tris,
                half_w * 1.6,
                y_bot - 0.03 * h,
                y_top + 0.03 * h,
            );
            hits.clear();
            for j in 0..NY {
                let y = y_bot + (y_top - y_bot) * j as f32 / (NY - 1) as f32;
                for i in 0..NX {
                    let x = -half_w + 2.0 * half_w * i as f32 / (NX - 1) as f32;
                    hits.push(cast_front(verts, tris, &cand, x, y, 4.0));
                }
            }
            if hits.iter().all(Option::is_some) {
                break;
            }
        }
        assert!(
            hits.iter().all(Option::is_some),
            "female pelvic anatomy: no anterior pelvic skin under the vulva"
        );
        let mut layer = Layer::new();
        let mut index = vec![0u32; NX * NY];
        for j in 0..NY {
            let v = j as f32 / (NY - 1) as f32;
            let y = y_bot + (y_top - y_bot) * v;
            let t = (y - y_pubis) / h; // height fraction relative to pubis
            for i in 0..NX {
                let u = i as f32 / (NX - 1) as f32;
                let x = -half_w + 2.0 * half_w * u;
                let dx = x / h;
                let ax = dx.abs();
                let hit = hits[j * NX + i].expect("pelvic skin ray hit");

                // ---- anatomical height field, in units of standing height
                let mut f = 0.0f32;

                // Soft base cushion so the cleft floor stays above the scan
                // skin instead of z-fighting with it.
                let footprint = bell(dx / 0.014) * band(t, -0.035, -0.026, 0.014, 0.030);
                f += (0.0008 + 0.0016 * bf) * footprint;

                // Mons pubis: suprapubic fat pad, grows with body fat.
                let mons = bell((t - 0.015) / 0.012) * bell(dx / 0.014);
                f += (0.0006 + 0.010 * bf) * mons;

                // Labia majora: two longitudinal folds flanking the cleft.
                let lat_maj = bell((ax - 0.0096) / 0.0040);
                let y_maj = band(t, -0.034, -0.027, 0.002, 0.010);
                let shape_maj = 0.80 + 0.20 * bell((t + 0.011) / 0.017);
                f += (0.0020 + 0.0060 * bf) * lab_var * lat_maj * y_maj * shape_maj;

                // Pudendal cleft: a little lower than the fold crests.
                f -= 0.0008 * bell(dx / 0.0032) * y_maj;

                // Labia minora: thin, slightly wavy inner folds.
                let lat_min = bell((ax - 0.0036) / 0.0017);
                let y_min = band(t, -0.031, -0.025, -0.007, -0.002);
                let shape_min = 0.75 + 0.25 * bell((t + 0.016) / 0.014);
                f += (0.0008 + 0.0015 * min_var) * lat_min * y_min * shape_min;

                // Clitoral hood (prepuce) and glans.
                let hood = bell(dx / 0.0050) * bell((t + 0.0045) / 0.0042);
                f += 0.0018 * hood_var * hood;
                let glans = bell(dx / 0.0019) * bell((t + 0.0102) / 0.0024);
                f += 0.0012 * glans;

                // Vestibule recess and external introitus dimple.
                let vest = bell(dx / 0.0042) * band(t, -0.030, -0.024, -0.016, -0.008);
                f -= 0.0009 * vest;
                let introitus = bell(dx / 0.0030) * bell((t + 0.0215) / 0.0050);
                f -= 0.0010 * introitus;

                // Posterior fourchette.
                f += 0.0008 * bell(dx / 0.0026) * bell((t + 0.031) / 0.0022);

                let f = f.max(0.0004);

                // Feather the features to zero toward the rim, in grid
                // coordinates (the bottom edge is lifted per body until every
                // ray hits). Where the feather reaches zero the patch lies on
                // the scan skin, so there is no seam and no hole to hide.
                let vv = j as f32 / (NY - 1) as f32;
                let uu = i as f32 / (NX - 1) as f32;
                let w = smoothstep(0.0, 0.22, vv)
                    * (1.0 - smoothstep(0.68, 1.0, vv))
                    * (1.0 - smoothstep(0.52, 1.0, (2.0 * uu - 1.0).abs()));
                // The rim is flush with the scan skin (a tenth of a
                // millimetre above it, so the overlay never z-fights) and
                // tangent to it: the patch feathers out instead of ending
                // in a visible step.
                let lift = (w * f + 0.00008) * h;

                // Displace along world +Z (out of the pelvis), not along the
                // local surface normal: in the concave crotch the normals
                // tilt sideways, and a normal-offset height field would fold
                // over itself there. A frontal offset keeps (x, y) single
                // valued on every body shape.
                let p = add(hit.point, [0.0, 0.0, lift]);
                let anchor = {
                    let tri = tris[hit.tri as usize];
                    let mut k = 0;
                    for q in 1..3 {
                        if hit.bary[q] > hit.bary[k] {
                            k = q;
                        }
                    }
                    tri[k]
                };
                // Express the +Z lift in the hit triangle's rest frame so it
                // turns with the skin when the body is posed.
                let ht = tris[hit.tri as usize];
                let he1 = unit(sub(verts[ht[1] as usize], verts[ht[0] as usize]));
                let he2 = cross(hit.normal, he1);
                let local = [
                    dot([0.0, 0.0, lift], he1),
                    dot([0.0, 0.0, lift], he2),
                    dot([0.0, 0.0, lift], hit.normal),
                ];

                // Mucosal tint: inner labia, vestibule and glans. Multiplicative
                // so the clothed body colour stays the cloth colour.
                let inner = bell(dx / 0.0040) * band(t, -0.030, -0.024, -0.006, -0.0015);
                let deep = inner * (0.55 + 0.45 * bell((t + 0.020) / 0.012));
                let mut tint = [1.0f32; 3];
                tint[1] *= 1.0 - 0.22 * deep;
                tint[2] *= 1.0 - 0.20 * deep;
                let gm = glans.max(0.0) * 1.0;
                tint[1] *= 1.0 - 0.10 * gm.min(1.0);
                tint[2] *= 1.0 - 0.10 * gm.min(1.0);

                let bind = Bind {
                    tri: hit.tri,
                    bary: hit.bary,
                    local,
                    rest_area2: rest_area2(verts, tris[hit.tri as usize]),
                };
                index[j * NX + i] = layer.vertex(p, bind, anchor, tint);
            }
        }

        // Grid triangles, winding so normals face +Z (out of the front).
        for j in 0..NY - 1 {
            for i in 0..NX - 1 {
                let a = index[j * NX + i];
                let b = index[j * NX + i + 1];
                let c = index[(j + 1) * NX + i];
                let d = index[(j + 1) * NX + i + 1];
                layer.tri(a, b, d);
                layer.tri(a, d, c);
            }
        }
        PelvicAnatomy {
            form: PelvicForm::Female,
            rest_positions: layer.rest_positions,
            triangles: layer.triangles,
            bind: layer.bind,
            anchor: layer.anchor,
            tint: layer.tint,
        }
    }

    // -----------------------------------------------------------------------
    // Male: a swept shaft with glans and meatal pit, plus a lobed scrotum.
    // -----------------------------------------------------------------------

    fn male(
        verts: &[[f32; 3]],
        tris: &[[u32; 3]],
        y_pubis: f32,
        h: f32,
        recipe: &PersonRecipe,
    ) -> Self {
        let bf = recipe.body_fat.clamp(0.05, 0.50);
        let mut rng = Rng::new(recipe.seed ^ 0x9E75_1E11_5EED);
        let len_var = 0.92 + 0.16 * rng.uniform();
        let girth_var = 0.94 + 0.12 * rng.uniform();
        let sc_var = 0.94 + 0.12 * rng.uniform();

        // ---- root anchor on the pubic skin
        let cand = front_candidates(
            verts,
            tris,
            0.04 * h,
            y_pubis - 0.03 * h,
            y_pubis + 0.03 * h,
        );
        let y_root = y_pubis - 0.005 * h;
        let root = cast_front(verts, tris, &cand, 0.0, y_root, 4.0)
            .or_else(|| cast_front(verts, tris, &cand, 0.0, y_pubis - 0.012 * h, 4.0))
            .or_else(|| cast_front(verts, tris, &cand, 0.0, y_pubis, 4.0))
            .expect("male pubic skin exists");
        let rt = tris[root.tri as usize];
        let ra = verts[rt[0] as usize];
        let rb = verts[rt[1] as usize];
        let rn = root.normal;
        let re1 = unit(sub(rb, ra));
        let re2 = cross(rn, re1);
        let root_area2 = rest_area2(verts, rt);
        let root_anchor = {
            let mut k = 0;
            for q in 1..3 {
                if root.bary[q] > root.bary[k] {
                    k = q;
                }
            }
            rt[k]
        };
        let local_of = |p: [f32; 3]| -> [f32; 3] {
            let d = sub(p, root.point);
            [dot(d, re1), dot(d, re2), dot(d, rn)]
        };
        let root_bind = |p: [f32; 3]| Bind {
            tri: root.tri,
            bary: root.bary,
            local: local_of(p),
            rest_area2: root_area2,
        };

        let mut layer = Layer::new();

        // ---- shaft centreline
        // Height-scaled adult flaccid size: exposed length ~9 cm at 1.78 m,
        // shaft radius ~1.5 cm (girth ~9.3 cm). Body fat buries a little of
        // the base in the suprapubic fat pad.
        let fat_bury = 1.0 - 0.10 * smoothstep(0.15, 0.45, bf);
        let exposed = 0.051 * h * len_var * fat_bury;
        let burial = 0.011 * h;
        let total = exposed + burial;
        let n_seg = 28usize;
        let theta0 = 15.0f32.to_radians();
        let theta1 = 3.0f32.to_radians();

        let mut centre: Vec<[f32; 3]> = Vec::with_capacity(n_seg + 1);
        let mut tangents: Vec<[f32; 3]> = Vec::with_capacity(n_seg + 1);
        let mut c = sub(root.point, mul(rn, burial));
        centre.push(c);
        for k in 0..n_seg {
            let t0 = k as f32 / n_seg as f32;
            let t1 = (k + 1) as f32 / n_seg as f32;
            let tm = 0.5 * (t0 + t1);
            let th = theta0 + (theta1 - theta0) * smoothstep(0.0, 1.0, tm);
            let dir = [0.0, -th.cos(), th.sin()];
            c = add(c, mul(dir, total / n_seg as f32));
            centre.push(c);
            if k == 0 {
                let th_s = theta0;
                tangents.push([0.0, -th_s.cos(), th_s.sin()]);
            }
            let th_e = theta0 + (theta1 - theta0) * smoothstep(0.0, 1.0, t1);
            tangents.push([0.0, -th_e.cos(), th_e.sin()]);
        }

        // ---- radius profile
        let r_mid = 0.0084 * h * girth_var;
        let glans_len = 0.0138 * h * girth_var;
        let t_g = 1.0 - (glans_len / total).clamp(0.05, 0.45);

        // Station path fraction list: uniform shaft + dedicated glans rings.
        let mut stations: Vec<(f32, f32)> = Vec::new(); // (t along path, radius)
        let shaft_n = 24usize;
        let last_shaft_t = t_g * 0.985;
        for k in 0..=shaft_n {
            let t = last_shaft_t * k as f32 / shaft_n as f32;
            let mut r = r_mid * (1.0 + 0.055 * bell((t - 0.08) / 0.16));
            // A small dorsal curve of the shaft is already in the centreline.
            // Coronal sulcus: a slight narrowing just behind the glans.
            let sul = bell((t - t_g) / 0.030);
            r *= 1.0 - 0.10 * sul;
            // Fade the root inside the body to the buried radius.
            let root_taper = 0.86 + 0.14 * smoothstep(0.0, 0.10, t);
            r *= root_taper;
            stations.push((t, r));
        }
        let glans_u = [
            0.0f32, 0.07, 0.15, 0.26, 0.40, 0.55, 0.68, 0.79, 0.88, 0.94, 0.985,
        ];
        for &u in &glans_u {
            let t = t_g + (1.0 - t_g) * u;
            let flare = 0.90 + 0.16 * smoothstep(0.0, 0.18, u);
            let cap = (1.0 - 0.985 * u.powf(2.6)).max(0.0).sqrt();
            // Keep the last ring non-degenerate: the meatal ring follows it.
            let r = r_mid * flare * cap.max(0.11);
            stations.push((t, r));
        }
        let n_st = stations.len();
        // Station positions: sample the centreline at arbitrary t by linear
        // interpolation (the curve is smooth and uniformly sampled).
        let at = |t: f32| -> ([f32; 3], [f32; 3]) {
            let f = t.clamp(0.0, 1.0) * n_seg as f32;
            let i = (f.floor() as usize).min(n_seg - 1);
            let fr = f - i as f32;
            let p = add(centre[i], mul(sub(centre[i + 1], centre[i]), fr));
            let tan = unit(add(mul(tangents[i], 1.0 - fr), mul(tangents[i + 1], fr)));
            (p, tan)
        };

        const NS: usize = 16;
        let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n_st);
        for &(t, r) in &stations {
            let (c0, tan) = at(t);
            let e1 = [1.0, 0.0, 0.0];
            let e2 = unit(cross(tan, e1));
            let mut ring = Vec::with_capacity(NS);
            for k in 0..NS {
                let a = std::f32::consts::TAU * k as f32 / NS as f32;
                // Slightly wider than deep; the dorsoventral radius is 0.94 r.
                let p = add(c0, add(mul(e1, r * a.cos()), mul(e2, r * 0.94 * a.sin())));
                // Glans tint: the distal cap is mucosal.
                let gl = smoothstep(t_g, t_g + 0.035, t);
                let tint = [1.0, 1.0 - 0.14 * gl, 1.0 - 0.14 * gl];
                ring.push(layer.vertex(p, root_bind(p), root_anchor, tint));
            }
            rings.push(ring);
        }
        for si in 0..n_st - 1 {
            for k in 0..NS {
                let k2 = (k + 1) % NS;
                layer.tri(rings[si][k], rings[si][k2], rings[si + 1][k2]);
                layer.tri(rings[si][k], rings[si + 1][k2], rings[si + 1][k]);
            }
        }
        // Root cap: the fan is reversed so its normal faces back into the body.
        let (c_first, _) = at(stations[0].0);
        let ic = layer.vertex(c_first, root_bind(c_first), root_anchor, [1.0; 3]);
        for k in 0..NS {
            let k2 = (k + 1) % NS;
            layer.tri(ic, rings[0][k2], rings[0][k]);
        }

        // Meatal tip: an elliptical slit ring, recessed inner ring, and a
        // centre point slightly deeper. Tiny but non-degenerate.
        let (c_end, tan_end) = at(1.0);
        let e1 = [1.0, 0.0, 0.0];
        let e2 = unit(cross(tan_end, e1));
        let mut meatus = Vec::with_capacity(NS);
        for k in 0..NS {
            let a = std::f32::consts::TAU * k as f32 / NS as f32;
            // sagittal slit: narrow laterally, longer dorsoventrally.
            let rx = 0.0007 * h / 1.78;
            let ry = 0.0024 * h / 1.78;
            let p = add(c_end, add(mul(e1, rx * a.cos()), mul(e2, ry * a.sin())));
            meatus.push(layer.vertex(p, root_bind(p), root_anchor, [0.62, 0.44, 0.43]));
        }
        let last = &rings[n_st - 1];
        for k in 0..NS {
            let k2 = (k + 1) % NS;
            layer.tri(last[k], last[k2], meatus[k2]);
            layer.tri(last[k], meatus[k2], meatus[k]);
        }
        let recess_center = sub(c_end, mul(tan_end, 0.0022 * h / 1.78));
        let ir = layer.vertex(
            recess_center,
            root_bind(recess_center),
            root_anchor,
            [0.52, 0.36, 0.35],
        );
        let mut inner = Vec::with_capacity(NS);
        let rc = sub(c_end, mul(tan_end, 0.0009 * h / 1.78));
        for k in 0..NS {
            let a = std::f32::consts::TAU * k as f32 / NS as f32;
            let p = add(
                rc,
                add(mul(e1, 0.00045 * a.cos()), mul(e2, 0.0009 * a.sin())),
            );
            inner.push(layer.vertex(p, root_bind(p), root_anchor, [0.52, 0.36, 0.35]));
        }
        for k in 0..NS {
            let k2 = (k + 1) % NS;
            layer.tri(meatus[k], meatus[k2], inner[k2]);
            layer.tri(meatus[k], inner[k2], inner[k]);
            layer.tri(inner[k], inner[k2], ir);
        }

        // ---- scrotum: one closed two-lobed surface hanging below the root
        let sc_cy = root.point[1] - 0.0330 * h * sc_var;
        let sc_cz = root.point[2] - 0.0180 * h * sc_var;
        let sc_c = [0.0, sc_cy, sc_cz];
        let sc_rx = 0.0148 * h * sc_var * (0.94 + 0.10 * bell((bf - 0.25) / 0.18));
        let sc_ry = 0.0215 * h * sc_var;
        let sc_rz = 0.0115 * h * sc_var;

        const SR: usize = 13;
        const SN: usize = 24;
        let scrotum_point = |theta: f32, phi: f32| -> [f32; 3] {
            let (st, ct) = theta.sin_cos();
            let (sp, cp) = phi.sin_cos();
            let dx = st * cp;
            let dy = ct;
            let dz = st * sp;
            // Left lobe sits a little lower and wider (normal asymmetry).
            let left = smoothstep(-0.35, 0.35, dx);
            let lower = (1.0 - dy) * 0.5;
            let px = dx * sc_rx * (1.0 + 0.06 * left * lower);
            let py = sc_c[1] + dy * sc_ry - 0.0022 * h * left * lower;
            let mut pz = sc_c[2] + dz * sc_rz;
            // Median raphe: a soft vertical groove on the scrotal front.
            let front = smoothstep(-0.1, 0.6, dz);
            let groove = 0.20 * sc_rz * bell(dx / 0.32) * front * st;
            pz -= groove;
            // Two subtle testicular lobulations.
            let lobe = bell((dx.abs() - 0.50) / 0.30) * front * (0.65 + 0.35 * (1.0 - dy));
            pz += 0.07 * sc_rz * lobe * st;
            [px + sc_c[0], py, pz]
        };
        let sc_tint = |theta: f32| -> [f32; 3] {
            let k = 0.35 + 0.25 * (1.0 - theta.cos()) * 0.5;
            [1.0, 1.0 - 0.08 * k, 1.0 - 0.08 * k]
        };
        // Top pole
        let top_p = scrotum_point(0.0, 0.0);
        let top_i = layer.vertex(top_p, root_bind(top_p), root_anchor, sc_tint(0.0));
        let mut srings: Vec<Vec<u32>> = Vec::new();
        for i in 1..SR {
            let theta = std::f32::consts::PI * i as f32 / SR as f32;
            let mut r = Vec::with_capacity(SN);
            for j in 0..SN {
                let phi = std::f32::consts::TAU * j as f32 / SN as f32;
                let p = scrotum_point(theta, phi);
                r.push(layer.vertex(p, root_bind(p), root_anchor, sc_tint(theta)));
            }
            srings.push(r);
        }
        let bot_p = scrotum_point(std::f32::consts::PI, 0.0);
        let bot_i = layer.vertex(
            bot_p,
            root_bind(bot_p),
            root_anchor,
            sc_tint(std::f32::consts::PI),
        );
        // Top fan
        for j in 0..SN {
            let j2 = (j + 1) % SN;
            layer.tri(top_i, srings[0][j2], srings[0][j]);
        }
        // Belts
        for i in 0..srings.len() - 1 {
            for j in 0..SN {
                let j2 = (j + 1) % SN;
                layer.tri(srings[i][j], srings[i][j2], srings[i + 1][j2]);
                layer.tri(srings[i][j], srings[i + 1][j2], srings[i + 1][j]);
            }
        }
        let last_ring = srings.last().expect("rings");
        for j in 0..SN {
            let j2 = (j + 1) % SN;
            layer.tri(bot_i, last_ring[j], last_ring[j2]);
        }

        PelvicAnatomy {
            form: PelvicForm::Male,
            rest_positions: layer.rest_positions,
            triangles: layer.triangles,
            bind: layer.bind,
            anchor: layer.anchor,
            tint: layer.tint,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person::Person;

    fn boundary_vertices(tris: &[[u32; 3]]) -> Vec<u32> {
        let mut edges = std::collections::HashMap::new();
        for t in tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges
                    .entry(if a < b { (a, b) } else { (b, a) })
                    .or_insert(0u32) += 1;
            }
        }
        let mut vs: Vec<u32> = edges
            .iter()
            .filter(|e| *e.1 == 1)
            .flat_map(|(&(a, b), _)| [a, b])
            .collect();
        vs.sort_unstable();
        vs.dedup();
        vs
    }

    #[test]
    fn a_rigid_body_motion_carries_the_whole_layer() {
        for r in [
            PersonRecipe::woman(3, 1.66, 60.0),
            PersonRecipe::man(3, 1.78, 78.0),
        ] {
            let p = Person::new(&r).unwrap();
            let rest = p.rest_skin();
            let (rp, _) = p.pelvic.place(&rest);
            for (a, b) in rp.iter().zip(&p.pelvic.rest_positions) {
                assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-4));
            }
            // Rotate 30 degrees about Y and lift by 5 cm.
            let (s, c) = (30.0f32.to_radians().sin(), 30.0f32.to_radians().cos());
            let rot = |q: [f32; 3]| [c * q[0] + s * q[2], q[1] + 0.05, -s * q[0] + c * q[2]];
            let moved: Vec<[f32; 3]> = rest.iter().map(|&q| rot(q)).collect();
            let (mp, _) = p.pelvic.place(&moved);
            for (a, b) in mp.iter().zip(&rp) {
                let want = rot(*b);
                assert!(
                    (0..3).all(|k| (a[k] - want[k]).abs() < 2e-4),
                    "rigid motion: {a:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn female_rim_is_flush_and_the_male_layer_is_closed() {
        for (r, female) in [
            (PersonRecipe::woman(3, 1.66, 60.0), true),
            (PersonRecipe::man(3, 1.78, 78.0), false),
        ] {
            let p = Person::new(&r).unwrap();
            let g = &p.pelvic;
            let boundary = boundary_vertices(&g.triangles);
            if female {
                assert_eq!(boundary.len(), 2 * (49 + 61) - 4);
                for &b in &boundary {
                    let bind = g.bind[b as usize];
                    let off =
                        (bind.local[0].powi(2) + bind.local[1].powi(2) + bind.local[2].powi(2))
                            .sqrt();
                    // The rim sits on the host skin: less than a millimetre of
                    // lift, so there is no floating edge and no deep step.
                    assert!(off < 0.001, "rim offset {off}");
                    let anchor = g.bind[b as usize].bary;
                    assert!((anchor[0] + anchor[1] + anchor[2] - 1.0).abs() < 1e-4);
                }
                // Every vertex is within a reasonable distance of the host
                // skin: measure the local offset part of the binding.
                let max_off = g
                    .bind
                    .iter()
                    .map(|b| (b.local[0].powi(2) + b.local[1].powi(2) + b.local[2].powi(2)).sqrt())
                    .fold(0.0f32, f32::max);
                assert!(max_off < 0.025, "a female vertex floats {max_off} m");
            } else {
                assert!(boundary.is_empty(), "male parts must be closed");
                let vol: f32 = g
                    .triangles
                    .iter()
                    .map(|t| {
                        let (a, b, c) = (
                            g.rest_positions[t[0] as usize],
                            g.rest_positions[t[1] as usize],
                            g.rest_positions[t[2] as usize],
                        );
                        a[0] * (b[1] * c[2] - b[2] * c[1])
                            + a[1] * (b[2] * c[0] - b[0] * c[2])
                            + a[2] * (b[0] * c[1] - b[1] * c[0])
                    })
                    .sum::<f32>()
                    / 6.0;
                assert!(
                    vol > 0.0,
                    "outward winding encloses positive volume, got {vol}"
                );
            }
        }
    }
}
