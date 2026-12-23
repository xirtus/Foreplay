// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Optional authored pelvic soft-tissue slice on top of the canonical
//! [`AnatomyAsset`].
//!
//! This is the first, deliberately small, end-to-end data slice of the
//! pelvic system: a hollow canal / urethra tube of tissue tets, an
//! activatable muscle sleeve around the canal (left/right perineal and
//! levator groups), circumferential fibre guide points, and an inner lumen
//! wall that is part of the asset's own skin arrays and is embedded into the
//! new tets through ordinary [`crate::soa::SkinBinding`] records.
//!
//! It is **opt-in**: [`with_pelvic_system`] takes a generated asset and
//! returns a new, validated asset with extra tet positions, tets, tissue
//! group names, fibre guide points and skin arrays appended. The defaults
//! from [`crate::generate_anatomy`] are byte-for-byte unchanged, so every
//! existing count/gate stays valid. No new solver exists: the appended tets
//! are ordinary canonical tets that go through `AnatomyBridge::from_asset`
//! and `AnatomySolver` exactly like the tissue cage.
//!
//! Scope: see `docs/people/pelvic-system.md`. What this slice does not yet
//! include: distinct bulbospongiosus/ischiocavernosus/transverse perineal
//! muscle-loft records, corpora cavernosa/clitoridis, suspensory fascia
//! sheets, an anal canal, or a full external skin mapping for the
//! `foreplay-people` mesh (only the anatomy hull's lumen wall is bound).

use crate::soa::{
    AnatomyArrays, AnatomyAsset, Fiber, MuscleGroup, MuscleVertex, SkinBinding, pack_fixed_name,
};
use crate::{AnatomyDna, AnatomyError};

/// Which adult pelvic form the optional tissue slice describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PelvicSex {
    Female,
    Male,
}

/// Name suffixes appended to `tissue_group_names`; indices are relative to
/// the first new group id returned by [`with_pelvic_system`] (group base =
/// old tissue group count). Order is stable.
pub const GROUP_SUFFIXES: &[&str] = &[
    "pelvic_canal_wall",
    "pelvic_urethra_wall",
    "pelvic_bulbospongiosus_l",
    "pelvic_bulbospongiosus_r",
    "pelvic_levator_l",
    "pelvic_levator_r",
    "pelvic_anal_canal_wall",
];

/// Male-only control groups appended after [`GROUP_SUFFIXES`]: five shaft
/// segments (root → distal) and the glans cap. They are tet-volume groups
/// for a male corpus spongiosum/cavernosum-style shaft tube (original
/// procedural placement), not yet canonical `MuscleGroup` lofts.
pub const MALE_SHAFT_SUFFIXES: &[&str] = &[
    "pelvic_shaft_01",
    "pelvic_shaft_02",
    "pelvic_shaft_03",
    "pelvic_shaft_04",
    "pelvic_shaft_05",
    "pelvic_glans",
    "pelvic_foreskin",
];

/// Extra female-only tissue groups after the common seven: clitoral glans and
/// hood, labia majora/minora L/R and the vestibular bulbs L/R (all original
/// proxy tet volumes placed anterior to the canal).
pub const FEMALE_EXTRA_SUFFIXES: &[&str] = &[
    "pelvic_clitoris_glans",
    "pelvic_clitoris_hood",
    "pelvic_labia_majora_l",
    "pelvic_labia_majora_r",
    "pelvic_labia_minora_l",
    "pelvic_labia_minora_r",
    "pelvic_vestibular_bulb_l",
    "pelvic_vestibular_bulb_r",
];

/// Extra male-only tissue groups after `MALE_SHAFT_SUFFIXES`: scrotum wall and
/// the bilateral testicular lobes.
pub const MALE_EXTRA_SUFFIXES: &[&str] = &["pelvic_scrotum", "pelvic_testis_l", "pelvic_testis_r"];

/// Four anus-pull quadrant control groups (both sexes), appended after the
/// sex-specific extras. Tets are grouped by sector: 0-1 anterior, 2-3 right,
/// 4-5 posterior, 6-7 left (rest-ring order).
pub const ANUS_QUADRANT_SUFFIXES: &[&str] = &[
    "pelvic_anus_quadrant_ant",
    "pelvic_anus_quadrant_right",
    "pelvic_anus_quadrant_post",
    "pelvic_anus_quadrant_left",
];

// ---------------------------------------------------------------------------
// Female canal ↔ visible introitus shared contract
// ---------------------------------------------------------------------------

/// Female vaginal canal first ring centre and sizing, shared by the tet
/// generator here and the external layer in `foreplay-people` so the rim
/// collar can line up with the solver-visible canal.
pub const FEMALE_CANAL_STATIONS: usize = 5;
pub const FEMALE_CANAL_SECTORS: usize = 8;
/// Introitus centre offsets from the pubic-symphysis point (`y_pubis`,
/// `z_pubis`) in units of standing height. These match the most forward
/// skin point the external pelvic layer ray-casts at the mid-introitus row.
pub const FEMALE_CANAL_INTRO_OFFSET_Y: f32 = -0.0019;
pub const FEMALE_CANAL_INTRO_OFFSET_Z: f32 = -0.001899;
/// Apex offsets (unchanged from the original canal).
pub const FEMALE_CANAL_APEX_OFFSET_Y: f32 = 0.03246;
pub const FEMALE_CANAL_APEX_OFFSET_Z: f32 = -0.005963;
/// First-ring (introitus) inner radius in `h` units. The old canal began at
/// 0.0105 h, much wider than the visible introitus and 1.7 cm below it; the
/// ring now sits inside the cut aperture.
pub const FEMALE_CANAL_INNER_INTRO: f32 = 0.00315;
pub const FEMALE_CANAL_INNER_APEX: f32 = 0.0115;
pub const FEMALE_CANAL_OUTER_INTRO: f32 = 0.0065;
pub const FEMALE_CANAL_OUTER_APEX: f32 = 0.0160;

fn female_canal_axis(h: f32, y_pubis: f32, z_pubis: f32) -> ([f32; 3], [f32; 3]) {
    let intro = [
        0.0,
        y_pubis + FEMALE_CANAL_INTRO_OFFSET_Y * h,
        z_pubis + FEMALE_CANAL_INTRO_OFFSET_Z * h,
    ];
    let apex = [
        0.0,
        y_pubis + FEMALE_CANAL_APEX_OFFSET_Y * h,
        z_pubis + FEMALE_CANAL_APEX_OFFSET_Z * h,
    ];
    (intro, apex)
}

/// Centre of the female canal's first ring (the introitus mouth).
pub fn female_canal_intro(h: f32, y_pubis: f32, z_pubis: f32) -> [f32; 3] {
    female_canal_axis(h, y_pubis, z_pubis).0
}

/// Reference height used by the corrected crotch frame (same scale as
/// `foreplay_people::crotch::targets`).
const ANAL_REF_HEIGHT: f32 = 1.663_43;
/// Reference z_pubis at [`ANAL_REF_HEIGHT`] (m).
const ANAL_REF_Z_PUBIS: f32 = 0.071_676_52;

/// Corrected **external** anus centre (rest space): the corrected reference
/// arc point the perineum bed carries (`PerineumBed::anus_center`). Pass 5:
/// this is now the tet anal canal's first ring centre (`an0`), the anchor the
/// deep ring (`an1`) is re-aimed from and the centre the four anus quadrant
/// pull groups follow. It replaces the legacy `an0 = y_pubis - 0.055 h,
/// z_pubis - 0.030 h` anchor (+104.13 mm y / -27.77 mm z away).
pub fn anal_intro_center(h: f32, y_pubis: f32, z_pubis: f32) -> [f32; 3] {
    let s = h / ANAL_REF_HEIGHT;
    [0.0, y_pubis + 0.0076 * h, z_pubis + (-0.006 - ANAL_REF_Z_PUBIS) * s]
}

/// Deep end of the anal canal (`an1`), re-aimed from the corrected external
/// anus along the same inward/up canal axis the legacy tube used
/// (`+0.035 h` y into the body, `+0.020 h` z forward). The four
/// `pelvic_anus_quadrant_*` pull groups use the first 30 % of this axis.
pub fn anal_canal_deep(h: f32, y_pubis: f32, z_pubis: f32) -> [f32; 3] {
    let c = anal_intro_center(h, y_pubis, z_pubis);
    [c[0], c[1] + 0.035 * h, c[2] + 0.020 * h]
}

/// Depth of the perineum bed's funnel floor below the external anus plane
/// (metres). Mirrors `foreplay_people::perineum_bed::ANUS_DEPTH` — the
/// perineum funnel's closed floor used to sit here; pass 6 cuts it open and
/// starts the tet anal canal at the aperture.
pub const ANAL_CANAL_MOUTH_DEPTH: f32 = 0.0050;

/// Radius of the anal canal's mouth ring as a fraction of stature. This is
/// the aperture the perineum bed cuts in its funnel floor: pass 6 shrinks the
/// old `0.0065 h` intro ring (a tilted 10.8 mm circle that stuck out of the
/// skin plane on its forward half) to the pore opening and moves it down to
/// the floor (`anal_canal_mouth`). The ring is horizontal so it can share a
/// seam with the perineum bed's horizontal pore-floor collar.
pub const ANAL_CANAL_INTRO_RADIUS: f32 = 0.00065;

/// Centre of the anal canal's open mouth: the funnel floor point, directly
/// inward (up) from the corrected external anus by [`ANAL_CANAL_MOUTH_DEPTH`].
pub fn anal_canal_mouth(h: f32, y_pubis: f32, z_pubis: f32) -> [f32; 3] {
    let c = anal_intro_center(h, y_pubis, z_pubis);
    [c[0], c[1] + ANAL_CANAL_MOUTH_DEPTH, c[2]]
}

/// One inner-wall ring of the female canal, exactly as the tet tube's inner
/// ring vertices are generated (`station` 0 = introitus … 4 = apex).
pub fn female_canal_inner_ring(
    h: f32,
    y_pubis: f32,
    z_pubis: f32,
    station: usize,
) -> Option<[[f32; 3]; FEMALE_CANAL_SECTORS]> {
    if station >= FEMALE_CANAL_STATIONS {
        return None;
    }
    let mut out = [[0.0f32; 3]; FEMALE_CANAL_SECTORS];
    for (j, o) in out.iter_mut().enumerate() {
        let ang = std::f32::consts::TAU * j as f32 / FEMALE_CANAL_SECTORS as f32;
        *o = female_canal_inner_at(h, y_pubis, z_pubis, station, ang)?;
    }
    Some(out)
}

/// A point on an inner-wall ring of the female canal at an arbitrary angle
/// around the axis (the same circle the tet tube samples at 8 sectors). The
/// external rim collar samples this at its own rim angles so the rim is a
/// clean quad strip and still lies exactly on the first tet ring circle.
pub fn female_canal_inner_at(
    h: f32,
    y_pubis: f32,
    z_pubis: f32,
    station: usize,
    ang: f32,
) -> Option<[f32; 3]> {
    if station >= FEMALE_CANAL_STATIONS {
        return None;
    }
    let (a, b) = female_canal_axis(h, y_pubis, z_pubis);
    let axis = unit(sub(b, a));
    let e1 = unit(cross(axis, [0.0, 0.0, 1.0]));
    let e2 = unit(cross(axis, e1));
    let t = station as f32 / (FEMALE_CANAL_STATIONS - 1) as f32;
    let c = [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ];
    let r =
        (FEMALE_CANAL_INNER_INTRO + (FEMALE_CANAL_INNER_APEX - FEMALE_CANAL_INNER_INTRO) * t) * h;
    let radial = [
        e1[0] * ang.cos() + e2[0] * ang.sin(),
        e1[1] * ang.cos() + e2[1] * ang.sin(),
        e1[2] * ang.cos() + e2[2] * ang.sin(),
    ];
    Some([
        c[0] + radial[0] * r,
        c[1] + radial[1] * r,
        c[2] + radial[2] * r,
    ])
}

/// Counts of what an optional pelvic slice added.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelvicSliceSummary {
    /// First new tissue group id (an index into `tissue_group_names`).
    pub group_base: u32,
    pub new_tet_vertices: usize,
    pub new_tets: usize,
    pub new_skin_vertices: usize,
    pub new_skin_triangles: usize,
    pub new_fiber_points: usize,
    /// True for the female form (vaginal canal + urethra); false = urethra only.
    pub female: bool,
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-20);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Signed tet volume (positive when (b-a, c-a, d-a) is right handed).
fn tet_signed_volume(p: [[f32; 3]; 4]) -> f32 {
    dot(sub(p[1], p[0]), cross(sub(p[2], p[0]), sub(p[3], p[0]))) / 6.0
}

/// Canonical three row-major affine rows mapping a rest point to the
/// barycentric coordinates of vertices 1, 2 and 3 of a tet.
fn tet_inv_rest_rows(p: [[f32; 3]; 4]) -> [[f32; 4]; 3] {
    // Solve [e1 e2 e3]^T * lam = p - p0  (rows are the edge vectors with the
    // constant folded into the 4th column).
    let b = sub(p[1], p[0]);
    let c = sub(p[2], p[0]);
    let d = sub(p[3], p[0]);
    let m = [[b[0], c[0], d[0]], [b[1], c[1], d[1]], [b[2], c[2], d[2]]];
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = 1.0 / det;
    let minv = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ];
    let p0 = p[0];
    std::array::from_fn(|r| {
        [
            minv[r][0],
            minv[r][1],
            minv[r][2],
            -(minv[r][0] * p0[0] + minv[r][1] * p0[1] + minv[r][2] * p0[2]),
        ]
    })
}

struct Builder {
    verts: Vec<[f32; 3]>,
    tets: Vec<[u32; 4]>,
    groups: Vec<u32>,
    fiber_points: Vec<[f32; 4]>,
    fiber_dirs: Vec<[f32; 4]>,
    fiber_runs: Vec<(u32, u32)>, // (first_point, point_count) of appended guides
    /// (skin position, inward normal, uv, first tet that contains it)
    lumen_skin: Vec<([f32; 3], [f32; 3], [f32; 2], u32)>,
    lumen_skin_vid: Vec<u32>,
    lumen_tris: Vec<[u32; 3]>,
    group_base: u32,
    /// Use rings parallel to the xz plane (a horizontal seam) instead of the
    /// axis-perpendicular ring basis. Only the anal canal's mouth-to-deep
    /// tube sets this: its first ring must match the perineum bed's horizontal
    /// pore-floor aperture. Geometry is otherwise identical (same stations,
    /// sectors, centreline and radii).
    horizontal_rings: bool,
}

impl Builder {
    #[allow(clippy::too_many_arguments)]
    fn tube(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        r_in: (f32, f32),
        r_out: (f32, f32),
        stations: usize,
        ns: usize,
        group_of: &dyn Fn(usize, usize) -> u32,
        skin: bool,
        fibres: bool,
    ) -> Vec<u32> {
        let axis = unit(sub(b, a));
        let (e1, e2) = if self.horizontal_rings {
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        } else {
            let e1 = unit(cross(axis, [0.0, 0.0, 1.0]));
            (e1, unit(cross(axis, e1)))
        };
        let base = self.verts.len() as u32;
        let vid = |k: usize, j: usize, outer: bool| -> u32 {
            base + ((k * ns + ((j + ns) % ns)) * 2 + usize::from(outer)) as u32
        };
        let mut inner_skin_ids = Vec::new();
        for k in 0..stations {
            let t = k as f32 / (stations - 1).max(1) as f32;
            let c = [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ];
            let ri = r_in.0 + (r_in.1 - r_in.0) * t;
            let ro = r_out.0 + (r_out.1 - r_out.0) * t;
            for j in 0..ns {
                let ang = std::f32::consts::TAU * j as f32 / ns as f32;
                let radial = [
                    e1[0] * ang.cos() + e2[0] * ang.sin(),
                    e1[1] * ang.cos() + e2[1] * ang.sin(),
                    e1[2] * ang.cos() + e2[2] * ang.sin(),
                ];
                self.verts.push([
                    c[0] + radial[0] * ri,
                    c[1] + radial[1] * ri,
                    c[2] + radial[2] * ri,
                ]);
                self.verts.push([
                    c[0] + radial[0] * ro,
                    c[1] + radial[1] * ro,
                    c[2] + radial[2] * ro,
                ]);
                if skin {
                    inner_skin_ids.push(self.lumen_skin.len() as u32);
                    self.lumen_skin_vid.push(base + ((k * ns + j) * 2) as u32);
                    self.lumen_skin.push((
                        self.verts[base as usize + ((k * ns + j) * 2)],
                        [-radial[0], -radial[1], -radial[2]],
                        [j as f32 / ns as f32, t],
                        0,
                    ));
                }
                if fibres {
                    // Circumferential guide point on the sleeve's mid-surface.
                    let rm = 0.5 * (ri + ro);
                    let p = [
                        c[0] + radial[0] * rm,
                        c[1] + radial[1] * rm,
                        c[2] + radial[2] * rm,
                    ];
                    let tangent = unit(cross(axis, radial));
                    let q0 = self.fiber_points.len() as u32;
                    self.fiber_points.push([p[0], p[1], p[2], 0.0]);
                    self.fiber_dirs
                        .push([tangent[0], tangent[1], tangent[2], 0.01]);
                    self.fiber_points.push([p[0], p[1], p[2], 1.0]);
                    self.fiber_dirs
                        .push([tangent[0], tangent[1], tangent[2], 0.01]);
                    self.fiber_runs.push((q0, 2));
                }
            }
        }
        // Tets: one 2x2x2 cube per (station segment, sector), Kuhn 6-tet split.
        let mut first_tet_of_vertex = vec![u32::MAX; self.verts.len() - base as usize];
        let perms = [
            [0usize, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for k in 0..stations - 1 {
            for j in 0..ns {
                let mut cube = [0u32; 8];
                for bit0 in 0..2 {
                    for bit1 in 0..2 {
                        for bit2 in 0..2 {
                            let idx = bit0 + 2 * bit1 + 4 * bit2;
                            cube[idx] = vid(k + bit1, j + bit0, bit2 == 1);
                        }
                    }
                }
                for perm in perms {
                    let mut t = [
                        cube[0],
                        cube[1 << perm[0]],
                        cube[(1 << perm[0]) | (1 << perm[1])],
                        cube[7],
                    ];
                    let p = t.map(|i| self.verts[i as usize]);
                    if tet_signed_volume(p) < 0.0 {
                        t.swap(1, 2);
                    }
                    let ti = self.tets.len();
                    self.tets.push(t);
                    self.groups.push(group_of(k, j));
                    for &vi in &t {
                        let rel = vi as usize - base as usize;
                        if first_tet_of_vertex[rel] == u32::MAX {
                            first_tet_of_vertex[rel] = ti as u32;
                        }
                    }
                }
            }
        }
        if skin {
            for (slot, &sp) in inner_skin_ids.iter().enumerate() {
                // Record a tet that contains (is adjacent to) this inner ring vertex.
                let vi = base + (slot as u32) * 2;
                let rel = vi as usize - base as usize;
                self.lumen_skin[sp as usize].3 = first_tet_of_vertex[rel];
            }
            // Inner wall skin triangles: two per quad; wind so the geometric
            // normal points into the lumen (flip if it points outward).
            for k in 0..stations - 1 {
                for j in 0..ns {
                    let a0 = inner_skin_ids[k * ns + j];
                    let b0 = inner_skin_ids[k * ns + (j + 1) % ns];
                    let c0 = inner_skin_ids[(k + 1) * ns + j];
                    let d0 = inner_skin_ids[(k + 1) * ns + (j + 1) % ns];
                    for mut tri in [[a0, b0, d0], [a0, d0, c0]] {
                        let p = tri.map(|i| self.lumen_skin[i as usize].0);
                        let gn = cross(sub(p[1], p[0]), sub(p[2], p[0]));
                        let want = self.lumen_skin[tri[0] as usize].1;
                        if dot(gn, want) < 0.0 {
                            tri.swap(1, 2);
                        }
                        self.lumen_tris.push(tri);
                    }
                }
            }
        }
        inner_skin_ids
    }
}

/// Add the optional pelvic soft-tissue slice to `asset` (female: a vaginal
/// canal + urethra; male: urethra). Returns the new validated asset plus
/// its summary.
pub fn with_pelvic_system(
    asset: &AnatomyAsset,
    sex: PelvicSex,
) -> Result<(AnatomyAsset, PelvicSliceSummary), AnatomyError> {
    let mut arrays: AnatomyArrays = asset.to_arrays();
    let dna: AnatomyDna = arrays.dna[0];
    let h = dna.stature_m.max(0.5);
    // Pubic bone (symphysis) from the canonical skeleton.
    let mut ys = 0.0f32;
    let mut zs = 0.0f32;
    let mut nn = 0.0f32;
    for name in ["pubis.L", "pubis.R"] {
        for i in 0..arrays.bones.len() {
            if asset.bone_name(i) == Some(name) {
                ys += arrays.bones[i].tail[1];
                zs += arrays.bones[i].tail[2];
                nn += 1.0;
            }
        }
    }
    if nn == 0.0 {
        return Err(AnatomyError::InvalidBlob(
            "pelvic system: canonical skeleton has no pubis bones".into(),
        ));
    }
    let y0 = ys / nn;
    let z0 = zs / nn;

    let old_groups = arrays.tissue_group_names.len() as u32;
    let base = old_groups;
    let total = base + GROUP_SUFFIXES.len() as u32;
    let ms = arrays.muscle_pair_names.len() as u32; // appended names use a new pair each side?
    let _ = ms;

    let mut b = Builder {
        verts: Vec::new(),
        tets: Vec::new(),
        groups: Vec::new(),
        fiber_points: Vec::new(),
        fiber_dirs: Vec::new(),
        fiber_runs: Vec::new(),
        lumen_skin: Vec::new(),
        lumen_skin_vid: Vec::new(),
        lumen_tris: Vec::new(),
        group_base: base,
        horizontal_rings: false,
    };

    // Female vaginal canal: introitus -> apex; hollow tet ring (no caps).
    if sex == PelvicSex::Female {
        let intro = female_canal_intro(h, y0, z0);
        let apex = [
            0.0,
            y0 + FEMALE_CANAL_APEX_OFFSET_Y * h,
            z0 + FEMALE_CANAL_APEX_OFFSET_Z * h,
        ];
        b.tube(
            intro,
            apex,
            (FEMALE_CANAL_INNER_INTRO * h, FEMALE_CANAL_INNER_APEX * h),
            (FEMALE_CANAL_OUTER_INTRO * h, FEMALE_CANAL_OUTER_APEX * h),
            FEMALE_CANAL_STATIONS,
            FEMALE_CANAL_SECTORS,
            &|_k, _j| base,
            true,
            true,
        );
        // Perineal + levator sleeve around the middle and upper canal.
        b.tube(
            [
                intro[0] + 0.005 * h,
                intro[1] + 0.020 * h,
                intro[2] + 0.002 * h,
            ],
            [
                apex[0] + 0.005 * h,
                apex[1] - 0.004 * h,
                apex[2] + 0.005 * h,
            ],
            (0.0150 * h, 0.0160 * h),
            (0.0230 * h, 0.0250 * h),
            4,
            8,
            &|k, j| {
                if k < 2 {
                    if j < 4 { base + 2 } else { base + 3 }
                } else if j < 4 {
                    base + 4
                } else {
                    base + 5
                }
            },
            false,
            true,
        );
        // Female-only external / erectile structures (proxy tet volumes).
        let gb = base + GROUP_SUFFIXES.len() as u32; // 24
        // clitoral glans (slim tet ellipsoid just above the introitus)
        b.tube(
            [0.0, y0 - 0.0215 * h, z0 + 0.0155 * h],
            [0.0, y0 - 0.0180 * h, z0 + 0.0162 * h],
            (0.0022 * h, 0.0022 * h),
            (0.0032 * h, 0.0028 * h),
            3,
            6,
            &|_k, _j| gb,
            false,
            false,
        );
        // clitoral hood: ring around the glans, circumferential fibre guides
        b.tube(
            [0.0, y0 - 0.0235 * h, z0 + 0.0150 * h],
            [0.0, y0 - 0.0155 * h, z0 + 0.0165 * h],
            (0.0042 * h, 0.0040 * h),
            (0.0060 * h, 0.0058 * h),
            4,
            8,
            &|_k, _j| gb + 1,
            false,
            true,
        );
        // labia majora L/R (thin walled tet sleeves flanking the introitus)
        for (i, sx) in [(0usize, 1.0f32), (1, -1.0)] {
            b.tube(
                [sx * 0.0085 * h, y0 - 0.030 * h, z0 + 0.0140 * h],
                [sx * 0.0085 * h, y0 - 0.005 * h, z0 + 0.0135 * h],
                (0.0015 * h, 0.0017 * h),
                (0.0040 * h, 0.0038 * h),
                4,
                6,
                &|_k, _j| gb + 2 + i as u32,
                false,
                false,
            );
        }
        // labia minora L/R (circumferential guides; dynamic gate candidate)
        for (i, sx) in [(0usize, 1.0f32), (1, -1.0)] {
            b.tube(
                [sx * 0.0045 * h, y0 - 0.029 * h, z0 + 0.0155 * h],
                [sx * 0.0045 * h, y0 - 0.012 * h, z0 + 0.0150 * h],
                (0.0008 * h, 0.0010 * h),
                (0.0018 * h, 0.0022 * h),
                4,
                6,
                &|_k, _j| gb + 4 + i as u32,
                false,
                true,
            );
        }
        // vestibular bulbs L/R (deeper erectile tissue beside the canal)
        for (i, sx) in [(0usize, 1.0f32), (1, -1.0)] {
            b.tube(
                [sx * 0.0060 * h, y0 - 0.026 * h, z0 + 0.0110 * h],
                [sx * 0.0060 * h, y0 - 0.017 * h, z0 + 0.0090 * h],
                (0.0012 * h, 0.0012 * h),
                (0.0030 * h, 0.0030 * h),
                3,
                6,
                &|_k, _j| gb + 6 + i as u32,
                false,
                false,
            );
        }
    }

    // Urethra: a narrow hollow tube from the bladder neck to the perineum
    // (the female meatus is just above the introitus).
    let u0 = [0.0, y0 - 0.026 * h, z0 + 0.020 * h];
    let u1 = [0.0, y0 + 0.012 * h, z0 + 0.004 * h];
    b.tube(
        u0,
        u1,
        (0.0022 * h, 0.0026 * h),
        (0.0036 * h, 0.0042 * h),
        3,
        6,
        &|_k, _j| base + 1,
        false,
        false,
    );

    // Anal canal (both sexes): a short posterior hollow tube with an open
    // rim at the perineal pore floor. Pass 5 moved the tube from the legacy
    // anchor to the corrected anus; pass 6 cuts the perineum floor open and
    // makes the tube's intro ring the mouth of that aperture. The ring is
    // horizontal at the 5 mm floor and has the aperture radius
    // (ANAL_CANAL_INTRO_RADIUS * h = 1.08 mm at h 1.6634) so the bed's collar
    // can share its seam; the deep ring is still anal_canal_deep.
    let an0 = anal_intro_center(h, y0, z0);
    let an1 = anal_canal_deep(h, y0, z0);
    let mouth = anal_canal_mouth(h, y0, z0);
    b.horizontal_rings = true;
    b.tube(
        mouth,
        an1,
        (ANAL_CANAL_INTRO_RADIUS * h, 0.0075 * h),
        (0.0065 * h, 0.0105 * h),
        4,
        8,
        &|_k, _j| base + 6,
        true,
        true,
    );
    b.horizontal_rings = false;

    // Anus quadrant + pull control ring (both sexes): a thicker short sleeve
    // around the anal rim, its tets assigned to four quadrant groups by sector.
    let aqb = base
        + GROUP_SUFFIXES.len() as u32
        + match sex {
            PelvicSex::Female => FEMALE_EXTRA_SUFFIXES.len() as u32,
            PelvicSex::Male => (MALE_SHAFT_SUFFIXES.len() + MALE_EXTRA_SUFFIXES.len()) as u32,
        };
    let aq0 = [an0[0], an0[1], an0[2]];
    let aq1 = [
        an0[0] + (an1[0] - an0[0]) * 0.30,
        an0[1] + (an1[1] - an0[1]) * 0.30,
        an0[2] + (an1[2] - an0[2]) * 0.30,
    ];
    b.tube(
        aq0,
        aq1,
        (0.0115 * h, 0.0110 * h),
        (0.0145 * h, 0.0140 * h),
        3,
        8,
        &|_k, j| aqb + (j / 2) as u32,
        false,
        true,
    );

    // Male shaft control chain: one 8-sector hollow tube with 6 stations,
    // split into five shaft-segment groups (root -> distal) + a glans group.
    // This is the first "control topology" structure; it is not yet a
    // rotation chain (no bone controls) and is not part of an activation gate.
    let mut male_shaft_group_base = None;
    if sex == PelvicSex::Male {
        let gb = base + GROUP_SUFFIXES.len() as u32;
        male_shaft_group_base = Some(gb);
        let sr = [0.0, y0 - 0.010 * h, z0 + 0.020 * h];
        let st = [0.0, y0 - 0.050 * h, z0 + 0.055 * h];
        b.tube(
            sr,
            st,
            (0.0065 * h, 0.0060 * h),
            (0.0095 * h, 0.0090 * h),
            7,
            8,
            &|k, _j| if k < 5 { gb + k as u32 } else { gb + 5 },
            false,
            false,
        );
        // Foreskin sleeve: a hollow ring around the distal glans region
        // (stations 0.70..0.97 along the shaft), circumferential fibre guides.
        // Activation of `pelvic_foreskin` constricts this ring (new gate).
        let fc = |t: f32| -> [f32; 3] {
            [
                sr[0] + (st[0] - sr[0]) * t,
                sr[1] + (st[1] - sr[1]) * t,
                sr[2] + (st[2] - sr[2]) * t,
            ]
        };
        b.tube(
            fc(0.70),
            fc(0.97),
            (0.0110 * h, 0.0105 * h),
            (0.0135 * h, 0.0130 * h),
            4,
            8,
            &|_k, _j| gb + 6,
            false,
            true,
        );
        // Male extra structures: scrotum wall (fibre guides, dynamic gate) and
        // bilateral testicular lobes. `MALE_EXTRA_SUFFIXES` starts at gb+7.
        let eb = gb + MALE_SHAFT_SUFFIXES.len() as u32;
        b.tube(
            [0.0, y0 - 0.060 * h, z0 + 0.0200 * h],
            [0.0, y0 - 0.042 * h, z0 + 0.0220 * h],
            (0.0105 * h, 0.0100 * h),
            (0.0135 * h, 0.0130 * h),
            4,
            8,
            &|_k, _j| eb,
            false,
            true,
        );
        for (i, sx) in [(0usize, 1.0f32), (1, -1.0)] {
            b.tube(
                [sx * 0.0050 * h, y0 - 0.056 * h, z0 + 0.0210 * h],
                [sx * 0.0050 * h, y0 - 0.049 * h, z0 + 0.0210 * h],
                (0.0030 * h, 0.0030 * h),
                (0.0048 * h, 0.0048 * h),
                3,
                6,
                &|_k, _j| eb + 1 + i as u32,
                false,
                false,
            );
        }
    }

    // Append tets / groups.
    let t0 = arrays.tetrahedra.len();
    let v0 = arrays.tet_positions.len() as u32;
    let tet_positions_new: Vec<[f32; 4]> =
        b.verts.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
    let mut new_tets = Vec::new();
    let mut new_inv: Vec<[f32; 12]> = Vec::new();
    for t in &b.tets {
        let mut tt = [t[0] + v0, t[1] + v0, t[2] + v0, t[3] + v0];
        let p = tt.map(|i| b.verts[(i - v0) as usize]);
        if tet_signed_volume(p) < 0.0 {
            tt.swap(1, 2);
        }
        let p = tt.map(|i| b.verts[(i - v0) as usize]);
        new_tets.push(tt);
        let rows = tet_inv_rest_rows(p);
        let mut flat = [0.0f32; 12];
        for r in 0..3 {
            for c in 0..4 {
                flat[r * 4 + c] = rows[r][c];
            }
        }
        new_inv.push(flat);
    }
    arrays.tet_positions.extend(tet_positions_new);
    arrays.tetrahedra.extend(new_tets);
    arrays.tet_inv_rest.extend(new_inv);
    arrays.tet_groups.extend(b.groups.iter().map(|g| *g));
    for suffix in GROUP_SUFFIXES {
        arrays.tissue_group_names.push(pack_fixed_name(suffix));
    }
    if male_shaft_group_base.is_some() {
        for suffix in MALE_SHAFT_SUFFIXES {
            arrays.tissue_group_names.push(pack_fixed_name(suffix));
        }
    }
    match sex {
        PelvicSex::Female => {
            for suffix in FEMALE_EXTRA_SUFFIXES {
                arrays.tissue_group_names.push(pack_fixed_name(suffix));
            }
        }
        PelvicSex::Male => {
            for suffix in MALE_EXTRA_SUFFIXES {
                arrays.tissue_group_names.push(pack_fixed_name(suffix));
            }
        }
    }
    for suffix in ANUS_QUADRANT_SUFFIXES {
        arrays.tissue_group_names.push(pack_fixed_name(suffix));
    }
    let _ = t0;

    let n_fp = b.fiber_points.len();

    // Lumen-wall skin: add vertices, normals, UVs, triangles and bindings in
    // the asset's ordinary skin arrays. Each skin vertex is a corner of a new
    // tet (barycentric [1,0,0,0]); its one-bone weight is the nearest bone.
    let old_skin = arrays.rest_positions.len() as u32;
    let mut new_skin_v = 0usize;
    let mut new_skin_t = 0usize;
    if !b.lumen_skin.is_empty() {
        // nearest bone to a point (head/tail segment distance squared)
        let nearest_bone = |p: [f32; 3]| -> u32 {
            let mut best = (f32::INFINITY, 0u32);
            for (bi, bn) in arrays.bones.iter().enumerate() {
                for seg in [
                    [bn.head[0], bn.head[1], bn.head[2]],
                    [bn.tail[0], bn.tail[1], bn.tail[2]],
                ] {
                    let d = sub(seg, p);
                    let l2 = dot(d, d);
                    if l2 < best.0 {
                        best = (l2, bi as u32);
                    }
                }
            }
            best.1
        };
        let mut skin_map: Vec<u32> = Vec::with_capacity(b.lumen_skin.len());
        for (i, (p, n, uv, tet)) in b.lumen_skin.iter().enumerate() {
            let si = arrays.rest_positions.len() as u32;
            skin_map.push(si);
            arrays.rest_positions.push([p[0], p[1], p[2], 1.0]);
            arrays.rest_normals.push([n[0], n[1], n[2], 0.0]);
            arrays.rest_uv.push(*uv);
            let bi = nearest_bone(*p);
            let mut sb = SkinBinding::default();
            sb.bones[0] = bi;
            sb.weights[0] = 1.0;
            sb.tet = t0 as u32 + *tet;
            let tt = arrays.tetrahedra[sb.tet as usize];
            let tv = v0 + b.lumen_skin_vid[i];
            if let Some(slot) = tt.iter().position(|&x| x == tv) {
                sb.bary[slot] = 1.0;
            } else {
                return Err(AnatomyError::InvalidBlob(
                    "pelvic system: lumen skin vertex not on its tet".into(),
                ));
            }
            arrays.skin_bindings.push(sb);
        }
        for tri in &b.lumen_tris {
            arrays.skin_triangles.push([
                skin_map[tri[0] as usize],
                skin_map[tri[1] as usize],
                skin_map[tri[2] as usize],
            ]);
            new_skin_t += 1;
        }
        new_skin_v = b.lumen_skin.len();
        let _ = old_skin;
    }

    append_pelvic_muscle_lofts(&mut arrays, h)?;
    // Fibre guide points feed the bridge's nearest-fibre sampling. They now
    // belong to the fibre range of the last canonical new muscle group
    // (`transverse_perineal` right) instead of extending an old group's range.
    // Contiguous: that group's centreline fibre is the last fibre before them.
    if !b.fiber_runs.is_empty() {
        let group_index = (arrays.muscle_groups.len() - 1) as u32;
        let mut cursor = arrays.fiber_points.len() as u32;
        arrays.fiber_points.extend(b.fiber_points.iter());
        arrays.fiber_directions.extend(b.fiber_dirs.iter());
        for &(_first, count) in &b.fiber_runs {
            arrays.muscle_fibers.push(Fiber {
                group: group_index,
                first_point: cursor,
                point_count: count,
                flags: 0,
            });
            cursor += count;
        }
        let n_guides = b.fiber_runs.len() as u32;
        if let Some(g) = arrays.muscle_groups.last_mut() {
            g.fiber_count += n_guides;
        }
    }
    let out = AnatomyAsset::from_arrays(arrays)?;
    let summary = PelvicSliceSummary {
        group_base: base,
        new_tet_vertices: b.verts.len(),
        new_tets: b.tets.len(),
        new_skin_vertices: new_skin_v,
        new_skin_triangles: new_skin_t,
        new_fiber_points: n_fp,
        female: sex == PelvicSex::Female,
    };
    let _ = (total, ms, MuscleGroup::default());
    Ok((out, summary))
}

// ---------------------------------------------------------------------------
// Male shaft control driver: one pose control -> progressive distributed bend
// ---------------------------------------------------------------------------

/// Maximum total bend of the distal shaft at `control = ±1` (radians).
/// Roughly 57 degrees; the driver is a geometric control pose on solved cage
/// positions, not a simulated erection and not a shape-key stack.
pub const SHAFT_MAX_BEND_RADIANS: f32 = 1.0;

/// Rest-space chain data for the male shaft control (the five
/// `pelvic_shaft_01..05` groups plus `pelvic_glans`). Built once from the
/// appended asset; applied to cage/skin positions after the solver has run.
#[derive(Clone, Debug)]
pub struct ShaftControl {
    /// Root pivot (centre of the first ring); stays fixed under `bend`.
    pub pivot: [f32; 3],
    /// Unit rest axis root -> glans.
    pub axis: [f32; 3],
    /// Rest length root ring -> distal ring (metres).
    pub length: f32,
    /// Rotation axis for the bend (perpendicular to `axis`).
    pub bend_axis: [f32; 3],
    /// (cage vertex id, normalised distance along the shaft 0..1)
    pub vertices: Vec<(u32, f32)>,
}

fn centroid(asset: &AnatomyAsset, tet_range: impl Iterator<Item = usize>) -> [f32; 3] {
    let tets = asset.tetrahedra();
    let pos = asset.tet_positions();
    let mut c = [0.0f64; 3];
    let mut n = 0u64;
    for ti in tet_range {
        for &v in &tets[ti] {
            let p = pos[v as usize];
            c[0] += p[0] as f64;
            c[1] += p[1] as f64;
            c[2] += p[2] as f64;
            n += 1;
        }
    }
    let n = n.max(1) as f64;
    [(c[0] / n) as f32, (c[1] / n) as f32, (c[2] / n) as f32]
}

/// Return the group id for an appended tissue group name suffix
/// (for example `"pelvic_shaft_01"`), if the asset carries it.
pub fn pelvic_group_named(asset: &AnatomyAsset, name: &str) -> Option<u32> {
    asset
        .tissue_group_names()
        .iter()
        .enumerate()
        .find_map(|(i, n)| (crate::soa::fixed_name_str(n) == Some(name)).then_some(i as u32))
}

/// Build the male shaft control chain from a pelvic-sliced asset. Returns
/// `None` for an asset without the male shaft groups/tets.
pub fn shaft_control(asset: &AnatomyAsset) -> Option<ShaftControl> {
    let names = [
        "pelvic_shaft_01",
        "pelvic_shaft_02",
        "pelvic_shaft_03",
        "pelvic_shaft_04",
        "pelvic_shaft_05",
        "pelvic_glans",
    ];
    let gids: Vec<u32> = names
        .iter()
        .map(|n| pelvic_group_named(asset, n))
        .collect::<Option<Vec<_>>>()?;
    let tets = asset.tetrahedra();
    let groups = asset.tet_groups();
    let pos = asset.tet_positions();
    let in_shaft = |ti: usize| gids.contains(&groups[ti]);
    let first: Vec<usize> = (0..tets.len())
        .filter(|&ti| groups[ti] == gids[0])
        .collect();
    let last: Vec<usize> = (0..tets.len())
        .filter(|&ti| groups[ti] == gids[5])
        .collect();
    if first.is_empty() || last.is_empty() {
        return None;
    }
    let c0 = centroid(asset, first.iter().copied());
    let c1 = centroid(asset, last.iter().copied());
    let dv = sub(c1, c0);
    let length = dot(dv, dv).sqrt();
    if !(length > 1e-6) {
        return None;
    }
    let axis = unit(dv);

    // All cage vertices that belong to shaft tets, and their rest projection.
    let mut vids: Vec<u32> = (0..tets.len())
        .filter(|&ti| in_shaft(ti))
        .flat_map(|ti| tets[ti].iter().copied())
        .collect();
    vids.sort_unstable();
    vids.dedup();
    let proj = |v: u32| -> f32 {
        let p = pos[v as usize];
        let d = sub([p[0], p[1], p[2]], c0);
        dot(d, axis)
    };
    let tmin = vids.iter().map(|&v| proj(v)).fold(f32::INFINITY, f32::min);
    let tmax = vids
        .iter()
        .map(|&v| proj(v))
        .fold(f32::NEG_INFINITY, f32::max);
    let span = tmax - tmin;
    if !(span > 1e-6) {
        return None;
    }
    // Root pivot = mean of the first-ring vertices (projection within 10%
    // of the span from the root); this ring is the anchored root.
    let mut pivot = [0.0f32; 3];
    let mut np = 0u32;
    for &v in &vids {
        if proj(v) <= tmin + 0.1 * span {
            let p = pos[v as usize];
            pivot[0] += p[0];
            pivot[1] += p[1];
            pivot[2] += p[2];
            np += 1;
        }
    }
    pivot = [
        pivot[0] / np as f32,
        pivot[1] / np as f32,
        pivot[2] / np as f32,
    ];
    // A bend axis perpendicular to the shaft: world X when the shaft lies
    // (mostly) in the sagittal plane, else a derived perpendicular.
    let mut bend_axis = cross(axis, [1.0, 0.0, 0.0]);
    if dot(bend_axis, bend_axis) < 1e-6 {
        bend_axis = cross(axis, [0.0, 1.0, 0.0]);
    }
    let bend_axis = unit(bend_axis);
    let vertices = vids
        .into_iter()
        .map(|v| {
            let t = ((proj(v) - tmin) / span).clamp(0.0, 1.0);
            (v, t)
        })
        .collect();
    Some(ShaftControl {
        pivot,
        axis,
        length: span,
        bend_axis,
        vertices,
    })
}

impl ShaftControl {
    /// Apply a progressive bend to `positions` (solved cage positions in the
    /// same rest-space ordering). `control` is one normalised pose value in
    /// `-1..=1`: 0 is identity, ±1 bends to ±[`SHAFT_MAX_BEND_RADIANS`].
    /// The angular contribution grows with distance along the shaft
    /// (`smoothstep(t)`), so the root ring stays anchored and the glans
    /// rotates rigidly with the distal angle — no independent glans twist.
    pub fn bend(&self, positions: &mut [[f32; 3]], control: f32) {
        let control = if control.is_finite() {
            control.clamp(-1.0, 1.0)
        } else {
            return;
        };
        let total = control * SHAFT_MAX_BEND_RADIANS;
        if total == 0.0 {
            return;
        }
        let k = self.bend_axis;
        for &(v, t) in &self.vertices {
            let theta = total * (t * t * (3.0 - 2.0 * t)); // smoothstep: anchored at root
            if theta == 0.0 {
                continue;
            }
            let p = &mut positions[v as usize];
            let q = [
                p[0] - self.pivot[0],
                p[1] - self.pivot[1],
                p[2] - self.pivot[2],
            ];
            let (s, c) = theta.sin_cos();
            let kxv = cross(k, q);
            let kd = dot(k, q) * (1.0 - c);
            let r = [
                q[0] * c + kxv[0] * s + k[0] * kd,
                q[1] * c + kxv[1] * s + k[1] * kd,
                q[2] * c + kxv[2] * s + k[2] * kd,
            ];
            *p = [
                r[0] + self.pivot[0],
                r[1] + self.pivot[1],
                r[2] + self.pivot[2],
            ];
        }
    }

    /// Centre of the glans group in the supplied positions (helper for gates:
    /// shows the distal end stayed attached and did not invert).
    pub fn glans_center(&self, positions: &[[f32; 3]]) -> Option<[f32; 3]> {
        let mut c = [0.0f32; 3];
        let mut n = 0u32;
        for &(v, t) in &self.vertices {
            if t >= 0.999 {
                c[0] += positions[v as usize][0];
                c[1] += positions[v as usize][1];
                c[2] += positions[v as usize][2];
                n += 1;
            }
        }
        (n > 0).then(|| [c[0] / n as f32, c[1] / n as f32, c[2] / n as f32])
    }
}

// ---------------------------------------------------------------------------
// Canonical pelvic MuscleGroup lofts + attachments + pins
// ---------------------------------------------------------------------------

/// Name the four new bilateral pelvic muscle pairs appended by
/// [`with_pelvic_system`]. They are original proxy lofts between canonical
/// pelvic landmarks (pubic crest, ischial tuberosity, coccyx) — not measured
/// anatomy and not copied from any reference rig.
pub const PELVIC_MUSCLE_PAIR_NAMES: &[&str] = &[
    "bulbospongiosus",
    "ischiocavernosus",
    "levator_ani",
    "transverse_perineal",
];

fn landmark_by(arrays: &AnatomyArrays, name: &str, side: u32) -> Option<usize> {
    arrays.landmarks.iter().position(|lm| {
        crate::landmark_name(lm.landmark_id) == Some(name) && (side == 2 || lm.side == side)
    })
}

/// Append eight canonical `MuscleGroup` rows (four bilateral pairs) with closed
/// proxy lofts, two attachment anchors each, paired origin/insertion pins, and
/// one centreline fiber each. Returns the index of the first new muscle group.
fn append_pelvic_muscle_lofts(arrays: &mut AnatomyArrays, h: f32) -> Result<u32, AnatomyError> {
    let pair_base = arrays.muscle_pair_names.len() as u32;
    for name in PELVIC_MUSCLE_PAIR_NAMES {
        arrays.muscle_pair_names.push(pack_fixed_name(name));
    }
    let group_base = arrays.muscle_groups.len() as u32;
    let ns = 6usize;
    let ring_t: [f32; 4] = [0.18, 0.40, 0.62, 0.85];
    let rmax_by_pair = [0.0080f32 * h, 0.0060 * h, 0.0070 * h, 0.0050 * h];
    // (origin landmark name, insertion landmark name, insertion is midline)
    let defs: [(&str, &str, bool); 4] = [
        ("pubic_crest", "ischial_tuberosity", false),
        ("ischial_tuberosity", "pubic_crest", false),
        ("pubic_crest", "coccyx", true),
        ("ischial_tuberosity", "coccyx", true),
    ];

    for (p, &(o_name, i_name, i_mid)) in defs.iter().enumerate() {
        for side in [0u32, 1u32] {
            let oi = landmark_by(arrays, o_name, side).ok_or_else(|| {
                AnatomyError::InvalidBlob(format!("pelvic muscle landmark missing: {o_name}"))
            })?;
            let ii =
                landmark_by(arrays, i_name, if i_mid { 2 } else { side }).ok_or_else(|| {
                    AnatomyError::InvalidBlob(format!("pelvic muscle landmark missing: {i_name}"))
                })?;
            let o = [
                arrays.landmarks[oi].position[0],
                arrays.landmarks[oi].position[1],
                arrays.landmarks[oi].position[2],
            ];
            let i = [
                arrays.landmarks[ii].position[0],
                arrays.landmarks[ii].position[1],
                arrays.landmarks[ii].position[2],
            ];
            let ax = sub(i, o);
            let len = dot(ax, ax).sqrt();
            if !(len > 1e-5) {
                return Err(AnatomyError::InvalidBlob(
                    "pelvic muscle anchor landmarks coincide".into(),
                ));
            }
            let axis = unit(ax);
            let e1 = unit(cross(axis, [0.0, 1.0, 0.0]));
            let e2 = unit(cross(axis, e1));
            let rmax = rmax_by_pair[p];

            let g = arrays.muscle_groups.len() as u32;
            let first_vertex = arrays.muscle_vertices.len() as u32;
            let group_side = if side == 0 {
                crate::soa::SIDE_LEFT
            } else {
                crate::soa::SIDE_RIGHT
            };

            // Ring vertices (4 rings x ns) + two cap-centre anchor vertices.
            for (ri, &t) in ring_t.iter().enumerate() {
                let c = [o[0] + ax[0] * t, o[1] + ax[1] * t, o[2] + ax[2] * t];
                let r = rmax * (0.35 + 0.65 * (std::f32::consts::PI * t).sin());
                for j in 0..ns {
                    let a = std::f32::consts::TAU * j as f32 / ns as f32;
                    let radial = [
                        e1[0] * a.cos() + e2[0] * a.sin(),
                        e1[1] * a.cos() + e2[1] * a.sin(),
                        e1[2] * a.cos() + e2[2] * a.sin(),
                    ];
                    let p = [
                        c[0] + radial[0] * r,
                        c[1] + radial[1] * r,
                        c[2] + radial[2] * r,
                    ];
                    arrays.muscle_vertices.push(MuscleVertex {
                        position: [p[0], p[1], p[2], 1.0],
                        normal: [radial[0], radial[1], radial[2], 0.0],
                        group: g,
                        flags: 0,
                        tendon_weight: (1.0 - (std::f32::consts::PI * t).sin()).clamp(0.0, 1.0),
                        skin_weight: 0.25,
                        u: j as f32 / ns as f32,
                        v: t,
                    });
                    let _ = ri;
                }
            }
            let origin_v = arrays.muscle_vertices.len() as u32; // cap centre = pinned anchor
            let mut mv = MuscleVertex {
                position: [o[0], o[1], o[2], 1.0],
                normal: [-axis[0], -axis[1], -axis[2], 0.0],
                group: g,
                flags: crate::soa::MUSCLE_VERTEX_PINNED
                    | crate::soa::MUSCLE_VERTEX_TENDON
                    | crate::soa::MUSCLE_VERTEX_CAP
                    | crate::soa::MUSCLE_VERTEX_ORIGIN_SIDE,
                tendon_weight: 1.0,
                skin_weight: 0.0,
                u: 0.5,
                v: 0.0,
            };
            arrays.muscle_vertices.push(mv);
            let insertion_v = arrays.muscle_vertices.len() as u32;
            mv.position = [i[0], i[1], i[2], 1.0];
            mv.normal = [axis[0], axis[1], axis[2], 0.0];
            mv.flags = crate::soa::MUSCLE_VERTEX_PINNED
                | crate::soa::MUSCLE_VERTEX_TENDON
                | crate::soa::MUSCLE_VERTEX_CAP
                | crate::soa::MUSCLE_VERTEX_INSERTION_SIDE;
            mv.tendon_weight = 1.0;
            mv.v = 1.0;
            arrays.muscle_vertices.push(mv);

            // Closed proxy loft: ring quads + caps.
            let first_triangle = arrays.muscle_triangles.len() as u32;
            let ring_v =
                |ri: usize, j: usize| -> u32 { first_vertex + (ri * ns + (j % ns)) as u32 };
            for ri in 0..ring_t.len() - 1 {
                for j in 0..ns {
                    let a = ring_v(ri, j);
                    let b = ring_v(ri, j + 1);
                    let c = ring_v(ri + 1, j + 1);
                    let d = ring_v(ri + 1, j);
                    arrays.muscle_triangles.push([a, b, c]);
                    arrays.muscle_triangles.push([a, c, d]);
                }
            }
            for j in 0..ns {
                arrays
                    .muscle_triangles
                    .push([origin_v, ring_v(0, j + 1), ring_v(0, j)]);
                let last = ring_t.len() - 1;
                arrays
                    .muscle_triangles
                    .push([insertion_v, ring_v(last, j), ring_v(last, j + 1)]);
            }
            let triangle_count = arrays.muscle_triangles.len() as u32 - first_triangle;

            // Signed volume of the closed proxy (use absolute value).
            let mut v6 = 0.0f64;
            for t in &arrays.muscle_triangles[first_triangle as usize..] {
                let a = from4v(arrays.muscle_vertices[t[0] as usize].position);
                let b = from4v(arrays.muscle_vertices[t[1] as usize].position);
                let c = from4v(arrays.muscle_vertices[t[2] as usize].position);
                v6 += (a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
                    - a[1] as f64 * (b[0] as f64 * c[2] as f64 - b[2] as f64 * c[0] as f64)
                    + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64))
                    / 6.0;
            }
            let rest_volume_m3 = v6.abs() as f32;

            // One centreline fiber (4 segments along the proxy axis).
            let first_fiber = arrays.muscle_fibers.len() as u32;
            let first_point = arrays.fiber_points.len() as u32;
            let npts = 5usize;
            for k in 0..npts {
                let t = k as f32 / (npts - 1) as f32;
                let p = [o[0] + ax[0] * t, o[1] + ax[1] * t, o[2] + ax[2] * t];
                arrays.fiber_points.push([p[0], p[1], p[2], t]);
                arrays
                    .fiber_directions
                    .push([axis[0], axis[1], axis[2], len / (npts - 1) as f32]);
            }
            arrays.muscle_fibers.push(Fiber {
                group: g,
                first_point,
                point_count: npts as u32,
                flags: crate::soa::FIBER_CENTERLINE,
            });

            // Attachments (origin, insertion) + paired pins at the anchor verts.
            let pull = axis;
            let origin_attachment = arrays.attachments.len() as u32;
            arrays.attachments.push(crate::soa::Attachment {
                muscle_group: g,
                kind: crate::soa::KIND_ORIGIN,
                landmark: oi as u32,
                bone: arrays.landmarks[oi].bone,
                position: arrays.landmarks[oi].position,
                pull_dir: [pull[0], pull[1], pull[2], 1.0],
                area_m2: 0.00015,
                flags: 0,
            });
            let insertion_attachment = arrays.attachments.len() as u32;
            arrays.attachments.push(crate::soa::Attachment {
                muscle_group: g,
                kind: crate::soa::KIND_INSERTION,
                landmark: ii as u32,
                bone: arrays.landmarks[ii].bone,
                position: arrays.landmarks[ii].position,
                pull_dir: [-pull[0], -pull[1], -pull[2], 1.0],
                area_m2: 0.00015,
                flags: 0,
            });
            arrays.pins.push(crate::soa::Pin {
                vertex: origin_v,
                muscle_group: g,
                attachment: origin_attachment,
                kind: crate::soa::KIND_ORIGIN,
                position: arrays.landmarks[oi].position,
                direction: [pull[0], pull[1], pull[2], 1.0],
            });
            arrays.pins.push(crate::soa::Pin {
                vertex: insertion_v,
                muscle_group: g,
                attachment: insertion_attachment,
                kind: crate::soa::KIND_INSERTION,
                position: arrays.landmarks[ii].position,
                direction: [-pull[0], -pull[1], -pull[2], 1.0],
            });

            arrays.muscle_groups.push(MuscleGroup {
                pair: pair_base + p as u32,
                side: group_side,
                flags: if p == 2 {
                    crate::soa::MUSCLE_FLAG_DEEP
                } else {
                    crate::soa::MUSCLE_FLAG_SUPERFICIAL
                },
                _reserved: 0,
                first_vertex,
                vertex_count: (insertion_v + 1 - first_vertex) as u32,
                first_triangle,
                triangle_count,
                first_fiber,
                fiber_count: 1,
                origin_attachment,
                insertion_attachment,
                max_stress_kpa: 120.0,
                tendon_fraction: 0.2,
                rest_volume_m3,
                activation_scale: 1.0,
            });
        }
    }
    Ok(group_base)
}

#[inline]
fn from4v(p: [f32; 4]) -> [f32; 3] {
    [p[0], p[1], p[2]]
}

/// Explicit mapping from the canonical pelvic `MuscleGroup` rows to the
/// solver-visible tet tissue group that currently implements the same
/// control. Only groups that have a tet sleeve counterpart are listed:
/// female `bulbospongiosus` -> `pelvic_bulbospongiosus_l/_r`,
/// female `levator_ani` -> `pelvic_levator_l/_r`. The other new canonical
/// muscle rows (ischiocavernosus, transverse perineal; and all male canonical
/// rows) have no solver-visible tet sleeve yet, so they are not in the map.
pub fn pelvic_muscle_solver_activation_map(asset: &AnatomyAsset) -> Vec<(u32, u32)> {
    let named = |suffix: &str| pelvic_group_named(asset, suffix);
    let mut out = Vec::new();
    for (gi, g) in asset.muscle_groups().iter().enumerate() {
        let Some(name) = crate::soa::fixed_name_str(&asset.muscle_pair_names()[g.pair as usize])
        else {
            continue;
        };
        let target = match (name, g.side) {
            ("bulbospongiosus", 0) => named("pelvic_bulbospongiosus_l"),
            ("bulbospongiosus", 1) => named("pelvic_bulbospongiosus_r"),
            ("levator_ani", 0) => named("pelvic_levator_l"),
            ("levator_ani", 1) => named("pelvic_levator_r"),
            _ => None,
        };
        if let Some(t) = target {
            // Only map to a tissue group that actually owns tet volume (the
            // female-only sleeve groups are empty names in the male slice).
            if asset.tet_groups().contains(&t) {
                out.push((gi as u32, t));
            }
        }
    }
    out
}
