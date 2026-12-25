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

use crate::face_detail::value_noise;
use crate::shape_space::{PersonaShapeSpace, ShapeBlockKind};

/// Number of learned head identity components.
pub const HEAD_COMPONENTS: usize = 20;

/// Expression shape index (within the expression block) that closes the left lids.
pub const EXPR_BLINK_LEFT: usize = 14;
/// Expression shape index that closes the right lids.
pub const EXPR_BLINK_RIGHT: usize = 15;
/// Inner brow raiser, left/right (MHR expression 67/68).
pub const EXPR_BROW_RAISE: [usize; 2] = [22, 23];
/// Outer brow raiser, left/right (MHR 111/112).
pub const EXPR_BROW_RAISE_OUTER: [usize; 2] = [66, 67];
/// Brow lowerer (frown), left/right (MHR 45/46).
pub const EXPR_FROWN: [usize; 2] = [0, 1];
/// Cheek raiser / squint, left/right (MHR 73/74).
pub const EXPR_CHEEK_RAISE: [usize; 2] = [28, 29];
/// Expression shape indices that pull the left / right mouth corner up and
/// out (zygomaticus major, the smile muscle; MHR shapes 77 and 78).
pub const EXPR_SMILE: [usize; 2] = [32, 33];
/// Jaw drop (chin down ~3 cm at full weight, about 18 degrees).
pub const EXPR_JAW_OPEN: usize = 24;
/// Jaw rotation in radians at full [`EXPR_JAW_OPEN`] (measured on the mean:
/// chin moves 3.9 cm at 12.4 cm from the jaw joint).
pub const JAW_OPEN_RADIANS: f32 = 0.32;
/// Upper lip raise, left and right.
pub const EXPR_UPPER_LIP_RAISE: [usize; 2] = [70, 71];
/// Lower lip pulled down, left and right.
pub const EXPR_LOWER_LIP_DOWN: [usize; 2] = [34, 36];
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

/// The shape of one person's brows, in centimetres on the mean head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrowShape {
    /// Height of the inner end above the lid opening (0.8 low .. 1.7 high).
    pub height: f32,
    /// How far the arch rises above the inner end (0 level .. 0.6 arched).
    pub arch: f32,
    /// How far the tail falls from the arch (0 .. 0.6).
    pub drop: f32,
    /// Thickness at the inner end (0.4 fine .. 1.0 bushy).
    pub thickness: f32,
    /// How full it is, 0.3 sparse .. 1 dense.
    pub density: f32,
}

impl BrowShape {
    /// Lower and upper edge above the lid opening at `t` (0 inner .. 1 tail).
    fn edges(&self, t: f32) -> (f32, f32) {
        let rise = (std::f32::consts::PI * (t / 0.7).min(1.0) * 0.5).sin().powf(1.3);
        let fall = smoothstep(0.62, 1.05, t);
        let centre = self.height + self.arch * rise - self.drop * fall;
        let thick = self.thickness * (1.0 - 0.62 * smoothstep(0.45, 1.05, t));
        // The inner end starts thin and high, so a resting face looks calm.
        let start = 1.0 - smoothstep(0.0, 0.3, t);
        let (centre, thick) = (centre + 0.06 * start, thick * (1.0 - 0.35 * start));
        (centre - 0.5 * thick, centre + 0.5 * thick)
    }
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
    /// Sculpt sliders (nose, eyes, brows, cheeks, jaw, chin, lips) on top of `head`.
    pub sculpt: crate::face_sculpt::FaceSculpt,
    /// Scalp hair cut (colour comes from `hair_colour`).
    pub hair: crate::scalp_hair::HairStyle,
    /// Raised brows, 0 .. 1.
    pub brow_raise: f32,
    /// Frown (brows down and together), 0 .. 1.
    pub frown: f32,
    /// Squint (cheeks up, lids narrowed), 0 .. 1; a smile adds some.
    pub squint: f32,
    /// Freckle density, 0 .. 1.
    pub freckles: f32,
    /// Beard stubble, 0 clean shaven .. 1 a few days' growth.
    pub stubble: f32,
    /// A grown beard and moustache.
    pub beard: crate::beard::Beard,
    /// Jaw open, 0 closed .. 1 wide (about 18 degrees).
    pub jaw_open: f32,
    /// Lips parted (upper lip up, lower lip down), 0 .. 1; shows the teeth.
    pub lips_part: f32,
    /// Fuller, darker brows, 0 as grown .. 1 strong.
    pub brow_fullness: f32,
    /// Brows darker or lighter than the hair makes them, -1 .. 1.
    pub brow_shade: f32,
    /// Thicker lashes, 0 as grown .. 1 dense.
    pub lash_fullness: f32,
    /// Extra redness of the nose, cheeks and lids, 0 .. 1.
    pub flush: f32,
    /// Lip colour, 0 bare .. 1 deep red.
    pub lip_colour: f32,
    /// 0 made-up lids and lips .. 1 bare skin.
    pub bare: f32,
    /// The brow's own shape; `None` gives the shared one.
    pub brow_shape: Option<BrowShape>,
    /// The right brow's shape where it differs from `brow_shape`.
    pub brow_shape_right: Option<BrowShape>,
    /// Lashes in small converging clusters, as they grow, instead of even rows.
    pub natural_lashes: bool,
    /// Shading of the thin skin around the eyes, 0 none .. 1 deep.
    pub eye_shade: f32,
    /// How far the skin colour of the two sides differs, 0 mirrored zones .. 1
    /// as in real people.
    pub uneven: f32,
    /// The eye opening's outline.
    pub eye_shape: crate::lid_shape::EyeShape,
    /// Dark natural roots under dyed hair, 0 .. 1.
    pub dark_roots: f32,
    /// Dye over grey hairs, 0 grown .. 1 fresh.
    pub hair_dye: f32,
    /// Changes to the haircut.
    pub hair_edit: crate::hair_edit::HairEdit,
    /// Changes to the irises and whites.
    pub eye_look: crate::person_looks::EyeLook,
    /// Teeth and gums.
    pub teeth: crate::person_looks::TeethLook,
    /// How the years show. `None` draws the plain lines of `age_years` only.
    pub aging: Option<crate::aging::AgeControls>,
    /// What lies on the skin, lashes, brows and lips.
    pub makeup: crate::makeup::Makeup,
}

impl FaceParams {
    /// Where their hair parts, as in [`crate::scalp_hair::HairParams::part`].
    #[must_use]
    pub fn hair_part(&self) -> f32 {
        if self.sex_spectrum > 0.5 { 0.6 } else { 0.3 }
    }
}

impl FaceParams {
    /// What the years add to eyes, teeth and hair; nothing for people without
    /// [`FaceParams::aging`].
    #[must_use]
    pub fn age_now(&self) -> Option<crate::aging::FaceAge> {
        self.aging.as_ref().map(|a| a.for_face(self))
    }

    /// Gives an eyeball this person's iris, white and pupil, as they are at
    /// their age.
    pub fn dress_eye(&self, eye: &mut EyeGlobe) {
        eye.look = self.eye_look;
        if let Some(age) = self.age_now() {
            age.dress_eye(eye);
        }
    }

    /// Their teeth at their age.
    #[must_use]
    pub fn teeth_now(&self) -> crate::person_looks::TeethLook {
        self.age_now().map_or(self.teeth, |a| a.teeth(self.teeth))
    }

    /// How much hair they have lost.
    #[must_use]
    pub fn hair_loss(&self) -> crate::scalp_hair::HairLoss {
        self.age_now().map_or_else(Default::default, |a| a.hair_loss())
    }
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
            sculpt: crate::face_sculpt::FaceSculpt::default(),
            hair: crate::scalp_hair::HairStyle::Short,
            brow_raise: 0.0,
            frown: 0.0,
            squint: 0.0,
            freckles: 0.0,
            stubble: 0.0,
            brow_shade: 0.0,
            beard: Default::default(),
            jaw_open: 0.0,
            lips_part: 0.0,
            brow_fullness: 0.0,
            lash_fullness: 0.0,
            flush: 0.0,
            lip_colour: 0.0,
            bare: 0.0,
            brow_shape: None,
            brow_shape_right: None,
            eye_shade: 0.0,
            uneven: 0.0,
            eye_shape: crate::lid_shape::EyeShape::default(),
            natural_lashes: false,
            dark_roots: 0.0,
            hair_dye: 0.0,
            hair_edit: Default::default(),
            eye_look: Default::default(),
            teeth: Default::default(),
            aging: None,
            makeup: Default::default(),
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
    /// Changes to the iris and white.
    pub look: crate::person_looks::EyeLook,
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

impl HairStrand {
    /// The same hair, `by` times as thick at the root.
    #[must_use]
    pub fn thickened(mut self, by: f32) -> Self {
        self.root_width *= by;
        self
    }

    /// The same hair cut to `keep` of its length (0 .. 1), from the root.
    #[must_use]
    pub fn shortened(mut self, keep: f32) -> Self {
        let root = self.points.first().copied().unwrap_or_default();
        for p in &mut self.points {
            *p = root + (*p - root) * keep;
        }
        self
    }
}

impl BrowShape {
    /// How much of the brow lies over the place `x` from the middle of the mean
    /// face and at height `y` (cm), 0 .. 1.
    pub(crate) fn cover_at(&self, x: f32, y: f32) -> f32 {
        // The band and the lid's top that `brow_roots` measures on the mean head.
        let t = (x - 1.15) / 4.39;
        if !(0.0..=1.0).contains(&t) {
            return 0.0;
        }
        let (lo, hi) = self.edges(t);
        let y = y - 162.75;
        smoothstep(lo - 0.08, lo + 0.08, y)
            * smoothstep(hi + 0.10, hi - 0.10, y)
            * (0.25 + 0.75 * smoothstep(0.02, 0.3, t))
            * smoothstep(1.0, 0.86, t)
    }

    /// The root as part of this brow, or `None` outside it.
    fn cut(&self, r: &BrowRoot) -> Option<BrowRoot> {
        let (lo, hi) = self.edges(r.along);
        let y = r.across;
        let edge = smoothstep(lo - 0.1, lo + 0.12, y) * smoothstep(hi + 0.12, hi - 0.16, y);
        let keep = edge
            * self.density
            * (1.0 - 0.3 * r.along)
            * (0.3 + 0.7 * smoothstep(0.0, 0.18, r.along))
            // The tail runs around the temple, where hairs bunch up seen from the front.
            * smoothstep(1.0, 0.86, r.along);
        (r.rand < keep).then(|| BrowRoot {
            across: ((y - lo) / (hi - lo).max(0.05)).clamp(0.0, 1.0),
            ..*r
        })
    }
}

/// A brow hair root on the skin, as a triangle and barycentric weights,
/// with its lie direction in the mean mesh (so it follows any identity).
#[derive(Debug, Clone, Copy, PartialEq)]
struct BrowRoot {
    tri: [u32; 3],
    bary: [f32; 3],
    along: f32,
    /// 0 lower edge .. 1 upper edge.
    across: f32,
    length: f32,
    rand: f32,
}

/// A triangle that joins the upper and lower lip, with its size at rest (cm).
#[derive(Debug, Clone, Copy, PartialEq)]
struct SeamTriangle {
    corners: [u32; 3],
    /// Sideways from the middle of the mouth.
    x: f32,
    height: f32,
    longest: f32,
}

/// The face rig: what was found once on the mean mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceRig {
    /// Left and right eye openings.
    pub eyes: [EyeOpening; 2],
    /// Region weights per vertex.
    pub regions: FaceRegions,
    /// Source mesh triangles with the eye-closing triangles removed (the
    /// lip seam is kept; see [`FaceRig::visible_faces`]).
    pub skin_faces: Vec<[u32; 3]>,
    /// The welded lip seam.
    seam: Vec<SeamTriangle>,
    /// Skin beside the seam near the lip corners. Where the seam's end is ragged, some of it still joins both lips.
    beside_seam: Vec<BesideSeam>,
    /// Two skull vertices (temples) for the posed scale, and their rest
    /// distance in cm.
    scale_ref: [u32; 2],
    scale_span: f32,
    brow_roots: [Vec<BrowRoot>; 2],
    /// Roots of the full brow: longer, level and dense.
    full_brow_roots: [Vec<BrowRoot>; 2],
    /// Roots over the whole brow area; a [`BrowShape`] picks from them.
    wide_brow_roots: [Vec<BrowRoot>; 2],
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

pub(crate) fn rand01(seed: u32, i: u32) -> f32 {
    (hash(seed ^ hash(i.wrapping_mul(0x9e37_79b9))) >> 8) as f32 / (1u32 << 24) as f32
}

pub(crate) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn tri_area(a: Vec3, b: Vec3, c: Vec3) -> f32 {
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

/// Skin beside the welded lip seam.
#[derive(Debug, Clone, PartialEq)]
struct BesideSeam {
    corners: [u32; 3],
    /// Rest edge lengths, cm.
    edges: [f32; 3],
    /// Runs from the upper lip to the lower.
    joins: bool,
}

/// Leaves out patches of under a dozen triangles that share no edge with the
/// rest: pinholes beside an opening, not part of it.
fn drop_specks(open: &mut std::collections::HashSet<[u32; 3]>) {
    const LEAST: usize = 12;
    let edges = |t: &[u32; 3]| [0, 1, 2].map(|k| edge_key(t[k], t[(k + 1) % 3]));
    let mut beside: std::collections::HashMap<(u32, u32), Vec<[u32; 3]>> =
        std::collections::HashMap::new();
    for t in open.iter() {
        for e in edges(t) {
            beside.entry(e).or_default().push(*t);
        }
    }
    let mut left = open.clone();
    while let Some(first) = left.iter().next().copied() {
        left.remove(&first);
        let mut patch = vec![first];
        let mut at = 0;
        while at < patch.len() {
            for t in edges(&patch[at]).iter().flat_map(|e| &beside[e]) {
                if left.remove(t) {
                    patch.push(*t);
                }
            }
            at += 1;
        }
        if patch.len() < LEAST {
            patch.iter().for_each(|t| {
                open.remove(t);
            });
        }
    }
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// True if some vertex of the patch is not on its boundary.
fn has_interior_vertex(patch: &[[u32; 3]]) -> bool {
    let mut count: HashMap<(u32, u32), u32> = HashMap::new();
    for f in patch {
        for k in 0..3 {
            *count.entry(edge_key(f[k], f[(k + 1) % 3])).or_default() += 1;
        }
    }
    let rim: std::collections::HashSet<u32> = count
        .iter()
        .filter(|&(_, &c)| c == 1)
        .flat_map(|(&(a, b), _)| [a, b])
        .collect();
    patch.iter().flatten().any(|v| !rim.contains(v))
}

/// The eye cap as a triangle strip: from its largest triangle, walks to both
/// corners through the edges that span the aperture. The span shrinks to a
/// quarter or less at a corner; the first longer span after that is lid skin.
fn cap_strip(rest_cm: &[Vec3], faces: &[[u32; 3]], seed: usize) -> Vec<[u32; 3]> {
    let mut by_edge: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, f) in faces.iter().enumerate() {
        for k in 0..3 {
            by_edge
                .entry(edge_key(f[k], f[(k + 1) % 3]))
                .or_default()
                .push(i);
        }
    }
    let len = |e: (u32, u32)| (rest_cm[e.0 as usize] - rest_cm[e.1 as usize]).length();
    let f = faces[seed];
    let mut spans = [0, 1, 2].map(|k| edge_key(f[k], f[(k + 1) % 3]));
    spans.sort_by(|&a, &b| len(b).total_cmp(&len(a)));
    let widest = len(spans[0]);
    let mut strip = vec![seed];
    for start in [spans[0], spans[1]] {
        let (mut at, mut span) = (seed, start);
        while let Some(&next) = by_edge[&span].iter().find(|&&j| j != at) {
            if strip.contains(&next) {
                break;
            }
            let Some(&tip) = faces[next].iter().find(|&&v| v != span.0 && v != span.1) else {
                break;
            };
            let (a, b) = (edge_key(tip, span.0), edge_key(tip, span.1));
            let wider = if len(a) > len(b) { a } else { b };
            if len(span) < 0.3 * widest && len(wider) > len(span) {
                break;
            }
            strip.push(next);
            (at, span) = (next, wider);
        }
    }
    strip.sort_unstable();
    strip.into_iter().map(|i| faces[i]).collect()
}

/// Finds one eye opening: the connected set of large triangles inside the
/// lid aperture near `centre_cm` on the mean mesh (in centimetres).
pub(crate) fn find_opening(rest_cm: &[Vec3], faces: &[[u32; 3]], side: f32) -> Option<EyeOpening> {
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
    let mut ofaces: Vec<[u32; 3]> = chosen.iter().map(|&i| faces[i]).collect();
    // The real cap is a triangle strip with every vertex on its rim. A vertex
    // inside the set means the size test also took lid skin (it does on lod1,
    // where lid triangles are as large as lod0's cap): walk the strip instead.
    if has_interior_vertex(&ofaces) {
        ofaces = cap_strip(rest_cm, faces, seed);
    }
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
    let bow = 0.12 * (-((ax - 0.62) / 0.42).powi(2)).exp() - 0.08 * (-(ax / 0.3).powi(2)).exp();
    let up = 0.62 * taper.powf(0.65) + bow;
    let low = 0.92 * taper.powf(0.55);
    let soft = 0.12;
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
            let q = Vec3::new((p.x - c.x) / 1.75, (p.y - c.y) / 1.3, 0.0);
            lid = lid.max(smoothstep(1.0, 0.6, q.length()) * smoothstep(9.0, 10.5, p.z));
        }
        r.lids[i] = lid;
        r.nose[i] = (blob(p, Vec3::new(0.0, 159.4, 14.4), Vec3::new(1.3, 3.2, 2.6))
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
        // The cheek line climbs from the mouth corner to the sideburn.
        let line = 157.0 - 2.4 * smoothstep(2.0, 3.4, ax) + 4.6 * smoothstep(3.0, 6.8, ax);
        let line = line + 0.5 * value_noise(p * 1.3, 0xBEA4);
        let lower_face = smoothstep(line + 0.9, line - 0.9, p.y) * smoothstep(148.0, 150.0, p.y);
        r.beard[i] =
            (lower_face * smoothstep(5.5, 3.0, p.z.min(14.0) - 8.0 + (6.0 - ax).max(0.0)) * front)
                .max(lower_face * smoothstep(7.0, 5.0, ax) * front)
                * (1.0 - r.lips[i]);
        r.ears[i] = smoothstep(5.6, 6.6, ax)
            * smoothstep(154.5, 156.0, p.y)
            * smoothstep(166.0, 164.5, p.y)
            * smoothstep(2.5, 5.0, p.z)
                .clamp(0.0, 1.0)
                .max(smoothstep(8.0, 5.0, p.z));
    }
    r
}

/// Where a brow lies on the mean face (centimetres): lower and upper edge over
/// its length, 0 inner head .. 1 tail.
#[derive(Clone, Copy)]
struct BrowBand {
    /// First and last |x|.
    x: [f32; 2],
    /// Top of the lid opening.
    eye_top_y: f32,
    full: bool,
}

impl BrowBand {
    fn new(eye_inner_x: f32, eye_outer_x: f32, eye_top_y: f32, full: bool) -> Self {
        let x = if full {
            [eye_inner_x - 0.5, eye_outer_x + 0.95]
        } else {
            [eye_inner_x - 0.25, eye_outer_x + 0.4]
        };
        Self { x, eye_top_y, full }
    }

    fn edges(&self, t: f32) -> (f32, f32) {
        let rise = (std::f32::consts::PI * (t / 0.66).min(1.0) * 0.5).sin();
        let fall = smoothstep(0.66, 1.0, t);
        // The full brow sits closer to the eye and runs level, with an even
        // thickness up to the arch; the plain one is thickest at its head.
        let (centre, thick) = if self.full {
            (0.85 + 0.55 * rise - 0.55 * fall, 0.85 - 0.12 * rise - 0.55 * fall)
        } else {
            (1.05 + 0.55 * rise - 0.55 * fall, 0.78 * (1.0 - t) + 0.26 * t)
        };
        let y = self.eye_top_y + centre;
        (y - thick * 0.45, y + thick * 0.55)
    }
}

/// The MHR lips are welded shut: one row of triangles joins the upper and
/// lower lip at the stomion, and it stretches into a pink membrane when the
/// mouth opens. Finds it by opening the mouth on the mean and keeping the
/// triangles near the lip line that stretch more than 5x. By the corners,
/// where the lips part less, it keeps the triangles deep in the slit that
/// join skin facing down (upper lip) to skin facing up (lower lip).
fn mouth_seam(space: &PersonaShapeSpace, rest_cm: &[Vec3]) -> Vec<[u32; 3]> {
    let Some(block) = space.block(ShapeBlockKind::Expression) else {
        return Vec::new();
    };
    let mut w = vec![0.0_f32; block.shapes.len()];
    let mut set = |i: usize, v: f32| {
        if let Some(x) = w.get_mut(i) {
            *x = v;
        }
    };
    set(EXPR_JAW_OPEN, 0.6);
    for i in EXPR_UPPER_LIP_RAISE {
        set(i, 1.0);
    }
    for i in EXPR_LOWER_LIP_DOWN {
        set(i, 0.6);
    }
    let mut open = space.mean.clone();
    block.apply(&mut open, &w);
    let normals = vertex_normals(rest_cm, &space.faces);
    space
        .faces
        .iter()
        .copied()
        .filter(|t| {
            let c =
                (rest_cm[t[0] as usize] + rest_cm[t[1] as usize] + rest_cm[t[2] as usize]) / 3.0;
            if c.x.abs() > 3.5 || c.y < 154.8 || c.y > 156.6 || c.z < 11.5 {
                return false;
            }
            if (1.0..2.4).contains(&c.x.abs()) {
                let sides = t.map(|i| {
                    let p = rest_cm[i as usize];
                    let u = (p.x / 2.45).clamp(-1.0, 1.0);
                    let high = p.y - (155.77 - 0.29 * u * u);
                    (high.abs() < 0.13 && p.z > 12.4)
                        .then(|| high / 0.3 - normals[i as usize].y > 0.0)
                });
                if let [Some(a), Some(b), Some(c)] = sides
                    && (a != b || b != c)
                {
                    return true;
                }
            }
            (0..3).any(|k| {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                let rest = (rest_cm[a] - rest_cm[b]).length() * 0.01;
                (open[a] - open[b]).length() > 5.0 * rest.max(1e-6)
            })
        })
        .collect()
}

/// Whether a rest triangle runs from one lip to the other, or is skin that may
/// stretch.
fn joins_lips(p: [Vec3; 3]) -> bool {
    let above = p.map(|p| {
        let u = (p.x / 2.45).clamp(-1.0, 1.0);
        p.y > 155.77 - 0.29 * u * u
    });
    above[0] != above[1] || above[1] != above[2]
}

/// [`mouth_seam`] with its ragged edge filled in, out to the lip corners.
pub(crate) fn whole_mouth_seam(space: &PersonaShapeSpace, rest_cm: &[Vec3]) -> Vec<[u32; 3]> {
    let mut seam = mouth_seam(space, rest_cm);
    let known: std::collections::HashSet<[u32; 3]> = seam.iter().copied().collect();
    seam.extend(space.faces.iter().filter(|t| !known.contains(*t)).filter(|t| {
        let p = t.map(|i| rest_cm[i as usize]);
        let c = (p[0] + p[1] + p[2]) / 3.0;
        c.x.abs() < 2.4
            && (154.9..156.2).contains(&c.y)
            && c.z > 11.5
            && joins_lips(p)
    }));
    seam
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
        let seam = mouth_seam(space, &rest_cm);
        let in_seam: std::collections::HashSet<[u32; 3]> = seam.iter().copied().collect();
        let beside_seam = space
            .faces
            .iter()
            .filter(|t| !in_seam.contains(*t))
            .filter_map(|&t| {
                let p = t.map(|i| rest_cm[i as usize]);
                let c = (p[0] + p[1] + p[2]) / 3.0;
                let near = (1.0..3.0).contains(&c.x.abs())
                    && (154.9..156.2).contains(&c.y)
                    && c.z > 11.0;
                near.then(|| BesideSeam {
                    corners: t,
                    edges: std::array::from_fn(|k| p[k].distance(p[(k + 1) % 3])),
                    joins: joins_lips(p),
                })
            })
            .collect();
        let seam = seam
            .into_iter()
            .map(|corners| {
                let p = corners.map(|i| rest_cm[i as usize]);
                let y = p.map(|p| p.y);
                SeamTriangle {
                    corners,
                    x: (p[0].x + p[1].x + p[2].x) / 3.0,
                    height: y[0].max(y[1]).max(y[2]) - y[0].min(y[1]).min(y[2]),
                    longest: (0..3)
                        .map(|k| (p[k] - p[(k + 1) % 3]).length())
                        .fold(0.0_f32, f32::max),
                }
            })
            .collect();
        let nearest = |q: Vec3| {
            (0..rest_cm.len())
                .min_by(|&a, &b| {
                    (rest_cm[a] - q)
                        .length_squared()
                        .total_cmp(&(rest_cm[b] - q).length_squared())
                })
                .unwrap_or(0) as u32
        };
        let scale_ref = [
            nearest(Vec3::new(6.5, 163.0, 6.0)),
            nearest(Vec3::new(-6.5, 163.0, 6.0)),
        ];
        let scale_span = (rest_cm[scale_ref[0] as usize] - rest_cm[scale_ref[1] as usize])
            .length()
            .max(1.0);
        let skin_faces = space
            .faces
            .iter()
            .copied()
            .filter(|f| !hidden.contains(f))
            .collect();
        let eyes = [left, right];
        let regions = regions_for(&rest_cm, &eyes);
        let roots = |band: Option<bool>| [0, 1].map(|k| {
            brow_roots(
                &rest_cm,
                &space.faces,
                &eyes[k],
                seed.wrapping_add(k as u32 * 7919),
                band,
            )
        });
        let (plain, full, wide) = (roots(Some(false)), roots(Some(true)), roots(None));
        Ok(Self {
            eyes,
            regions,
            skin_faces,
            seam,
            beside_seam,
            scale_ref,
            scale_span,
            brow_roots: plain,
            full_brow_roots: full,
            wide_brow_roots: wide,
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
        // Smile mix, judged by eye on open smiles: MHR's full smile shape
        // alone pulls the corners into a grimace and its cheek raise bunches
        // the cheeks into dark folds; a blend leaning on the soft smile
        // reads as a natural, relaxed smile.
        let sm = params.smile.clamp(0.0, 1.0);
        for i in EXPR_SMILE {
            expr[i] = sm * 0.6;
        }
        for i in EXPR_SMILE_SOFT {
            expr[i] = sm * 0.7;
        }
        for i in EXPR_BROW_RAISE {
            expr[i] = params.brow_raise.clamp(0.0, 1.0);
        }
        for i in EXPR_BROW_RAISE_OUTER {
            expr[i] = params.brow_raise.clamp(0.0, 1.0);
        }
        for i in EXPR_FROWN {
            expr[i] = params.frown.clamp(0.0, 1.0);
        }
        // A real (Duchenne) smile raises the cheeks a little too.
        for i in EXPR_CHEEK_RAISE {
            expr[i] = (params.squint + 0.1 * sm).clamp(0.0, 1.0);
        }
        expr[EXPR_JAW_OPEN] = params.jaw_open.clamp(0.0, 1.0);
        // The smile already lifts the upper lip; raising it further on top
        // folds the skin under the nose into a hard crease.
        let lp = params.lips_part.clamp(0.0, 1.0);
        for i in EXPR_UPPER_LIP_RAISE {
            expr[i] = 0.6 * lp * (1.0 - 0.8 * sm);
        }
        for i in EXPR_LOWER_LIP_DOWN {
            expr[i] = 0.7 * lp;
        }
        // Smiling eyes narrow only a touch: upper lids over the iris read as
        // sleepy or sinister (Andreas 12-19); the cheek raise lifts the lower lids.
        let lids = (params.lid_rest + 0.06 * sm).clamp(0.0, 1.0);
        expr[EXPR_BLINK_LEFT] = lids;
        expr[EXPR_BLINK_RIGHT] = lids;
        let mut pos = space.evaluate_with_face(body, &params.head, &expr, height_m);
        let mean_cm: Vec<Vec3> = space.mean.iter().map(|p| *p * 100.0).collect();
        let k = height_m / crate::face_sculpt::MEAN_HEIGHT_CM;
        for (p, m) in pos.iter_mut().zip(&mean_cm) {
            *p += crate::face_sculpt::eye_corner_cm(*m) * k;
        }
        params.sculpt.apply(&mean_cm, &mut pos, height_m);
        if params.eye_shape != crate::lid_shape::EyeShape::Round {
            for (i, d) in crate::lid_shape::almond_offsets(params.eye_shape, &self.eyes, &pos, lids) {
                pos[i] += d;
            }
            crate::lid_shape::smooth_lids(&self.eyes, &self.skin_faces, &mut pos);
        }
        pos
    }

    /// Skin triangles for evaluated `positions`. The welded lip seam opens
    /// where the lips have parted: from the middle out to the last place on
    /// each side where its triangles have grown much taller or stretched past
    /// 2.5x. Everything between opens with it, so the edge is clean, and
    /// closed lip corners stay closed.
    #[must_use]
    pub fn visible_faces(&self, positions: &[Vec3]) -> Vec<[u32; 3]> {
        /// Taller than at rest by this (cm): parted, not just full lips.
        const PARTED: f32 = 0.2;
        let [a, b] = self.scale_ref.map(|i| i as usize);
        let Some((pa, pb)) = positions.get(a).zip(positions.get(b)) else {
            return self.skin_faces.clone();
        };
        // Metres per rest cm, from the two temples.
        let s = (*pa - *pb).length() / self.scale_span;
        // Up on the posed head, square to the line between the temples.
        let across = (*pa - *pb).normalize_or(Vec3::X);
        let up = (Vec3::Y - across * across.y).normalize_or(Vec3::Y);
        let taller = |t: &SeamTriangle| {
            let y = t.corners.map(|i| positions[i as usize].dot(up));
            y[0].max(y[1]).max(y[2]) - y[0].min(y[1]).min(y[2]) > (t.height + PARTED) * s
        };
        // Shut lips that pucker or twist stretch too.
        if !self.seam.iter().any(taller) {
            return self.skin_faces.clone();
        }
        let parted = |t: &SeamTriangle| {
            let p = t.corners.map(|i| positions[i as usize]);
            taller(t)
                || (0..3).any(|k| (p[k] - p[(k + 1) % 3]).length() > 2.5 * t.longest * s)
        };
        // How far each side is open (rest cm from the middle).
        let mut reach = [-1.0_f32; 2];
        for t in self.seam.iter().filter(|t| parted(t)) {
            let side = &mut reach[usize::from(t.x < 0.0)];
            *side = side.max(t.x.abs());
        }
        let mut open: std::collections::HashSet<[u32; 3]> = self
            .seam
            .iter()
            .filter(|t| t.x.abs() <= reach[usize::from(t.x < 0.0)])
            .map(|t| t.corners)
            .collect();
        if reach.iter().any(|r| *r > 0.0) {
            // Real lip skin never triples in length; threads between the lips do.
            let thread = |t: &&BesideSeam| {
                t.joins
                    && (0..3).any(|k| {
                        let a = positions[t.corners[k] as usize];
                        let now = a.distance(positions[t.corners[(k + 1) % 3] as usize]) / s;
                        now > 0.12 && now > 3.0 * t.edges[k]
                    })
            };
            // From the opening outward, so no holes appear apart from it.
            let edges = |t: &[u32; 3]| [0, 1, 2].map(|k| edge_key(t[k], t[(k + 1) % 3]));
            let mut rim: std::collections::HashSet<(u32, u32)> =
                open.iter().flat_map(&edges).collect();
            let mut threads: Vec<[u32; 3]> =
                self.beside_seam.iter().filter(thread).map(|t| t.corners).collect();
            loop {
                let before = threads.len();
                threads.retain(|t| {
                    let apart = !edges(t).iter().any(|e| rim.contains(e));
                    if !apart {
                        rim.extend(edges(t));
                        open.insert(*t);
                    }
                    apart
                });
                if threads.len() == before {
                    break;
                }
            }
        }
        drop_specks(&mut open);
        // Strips one triangle wide, with the opening on both sides.
        for _ in 0..3 {
            let rim: std::collections::HashSet<u32> = open.iter().flatten().copied().collect();
            let strips = self.beside_seam.iter().map(|t| t.corners);
            open.extend(strips.filter(|t| t.iter().all(|i| rim.contains(i))));
        }
        self.skin_faces
            .iter()
            .copied()
            .filter(|t| !open.contains(t))
            .collect()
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

    /// Lashes as they grow: fine, each its own length and bend, longest and
    /// densest past the middle of the lid, leaving it forward and curling up at
    /// the ends. They come in order along each lid, so that mascara can join
    /// neighbours ([`crate::makeup::Makeup::lashes`]).
    #[must_use]
    pub fn natural_lashes(
        &self,
        normals: &[Vec3],
        eyes: &[EyeGlobe; 2],
        sex: f32,
        seed: u32,
    ) -> Vec<HairStrand> {
        let mut out = Vec::new();
        for (k, eye) in eyes.iter().enumerate() {
            for upper in [true, false] {
                let (margin, ids, count, len) = if upper {
                    (&eye.upper_margin, &self.eyes[k].upper, 125_u32, 0.0098)
                } else {
                    (&eye.lower_margin, &self.eyes[k].lower, 62, 0.0056)
                };
                let len = len * (1.0 - 0.25 * sex.clamp(0.0, 1.0));
                let cum = cumulative(margin);
                let total = *cum.last().unwrap_or(&0.0);
                let vert = if upper { Vec3::Y } else { -Vec3::Y };
                let key = seed ^ (k as u32 * 131 + u32::from(upper) * 17);
                for c in 0..count {
                    let q = |s: u32| rand01(key ^ (s * 977), c);
                    // Closer together toward the outer corner.
                    let at = (c as f32 + 0.5 + 1.6 * (q(1) - 0.5)).max(0.0) / count as f32;
                    let mid = (0.15 + 0.83 * at.min(1.0).powf(0.84)).clamp(0.0, 1.0);
                    let grown = 0.42 + 0.58 * smoothstep(0.15, 0.72, mid) - 0.24 * smoothstep(0.86, 1.0, mid);
                    // Always some that have only begun to grow.
                    let own = if q(2) < 0.22 { 0.40 + 0.35 * q(5) } else { 0.74 + 0.32 * q(5) };
                    let l = len * grown * own;
                    let (root, seg) = sample_polyline(margin, &cum, mid * total);
                    let nrm = (normals[ids[seg] as usize]
                        + normals[ids[(seg + 1).min(ids.len() - 1)] as usize])
                        .normalize_or(Vec3::Z);
                    let away = (root - eye.centre).normalize_or(Vec3::Z);
                    // They fan out from the middle of the lid, not quite in step.
                    let wave = (c as f32 * 0.37 + 6.3 * rand01(key, 3)).sin() * 0.10;
                    let lateral = Vec3::X * eye.side * ((mid - 0.42) * 1.25 + wave + 0.42 * (q(4) - 0.5));
                    let droop = if upper { -0.28 + 0.26 * (q(7) - 0.5) } else { 0.42 + 0.3 * (q(7) - 0.5) };
                    let mut d = (away * 0.8 + nrm * 0.25 + vert * droop + lateral * 0.42).normalize_or(Vec3::Z);
                    let curl = (vert + lateral * 0.35).normalize_or(vert)
                        * if upper { 0.13 + 0.12 * q(6) } else { 0.04 + 0.09 * q(6) };
                    // They leave the skin side of the lid's edge, in two or three
                    // rows, not the eyeball's.
                    let mut p = root + vert * (0.0002 + 0.0007 * q(8)) + away * 0.0001;
                    let mut points = Vec::with_capacity(9);
                    for s in 0..9 {
                        points.push(p);
                        p += d * (l / 8.0);
                        d = (d + curl * (0.35 + 0.2 * s as f32)).normalize_or(d);
                    }
                    out.push(HairStrand {
                        points,
                        root_width: 0.000085 + 0.00003 * q(9),
                        tip_width: 0.00001,
                    });
                }
            }
        }
        out
    }

    /// Beard stubble: short stiff hairs over the beard area, pointing down and
    /// out. `params.stubble` sets both how many grow and how long they are.
    #[must_use]
    pub fn stubble(
        &self,
        positions: &[Vec3],
        normals: &[Vec3],
        params: &FaceParams,
    ) -> Vec<HairStrand> {
        let amount = params.stubble.clamp(0.0, 1.0);
        let mut out = Vec::new();
        if amount <= 0.0 {
            return out;
        }
        for (fi, f) in self.skin_faces.iter().enumerate() {
            let f = f.map(|i| i as usize);
            let w = f.map(|i| self.regions.beard[i]);
            if w.iter().all(|&w| w < 0.02) {
                continue;
            }
            let [a, b, c] = f.map(|i| positions[i]);
            let id = fi as u32 * 32;
            // About 70 hairs per cm^2, as on a real beard.
            let expect = tri_area(a, b, c) * 1.0e4 * 70.0;
            let n = (expect + rand01(params.seed ^ 0x57B, id)) as u32;
            for h in 0..n.min(31) {
                let r = |s: u32| rand01(params.seed ^ s, id + h);
                let (mut u, mut v) = (r(0xB1), r(0xB2));
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let bary = [1.0 - u - v, u, v];
                let mix = |x: [Vec3; 3]| x[0] * bary[0] + x[1] * bary[1] + x[2] * bary[2];
                let weight: f32 = (0..3).map(|k| w[k] * bary[k]).sum();
                // Squared: thins out gradually up the cheeks, no drawn-on edge.
                if r(0xB3) > weight * weight * (0.45 + 0.55 * amount) {
                    continue;
                }
                let p = mix([a, b, c]);
                let n = mix(f.map(|i| normals[i])).normalize_or(Vec3::Z);
                let fall = Vec3::new(p.x.signum() * 0.25 + r(0xB4) - 0.5, -1.0, 0.0);
                let lie = (fall - n * fall.dot(n)).normalize_or(-Vec3::Y);
                let dir = (lie + n * 0.7).normalize_or(n);
                let len = (0.0006 + 0.0022 * amount) * (0.6 + 0.6 * r(0xB5));
                out.push(HairStrand {
                    points: vec![p, p + dir * (len * 0.5), p + (dir + lie * 0.15) * len],
                    root_width: 0.00009,
                    tip_width: 0.00006,
                });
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
        let full = params.brow_fullness.clamp(0.0, 1.0);
        // Between the two brow shapes, some hairs come from each.
        let shaped = params.brow_shape.map(|b| {
            let sides = [b, params.brow_shape_right.unwrap_or(b)];
            [0, 1].map(|k| self.wide_brow_roots[k].iter().filter_map(|r| sides[k].cut(r)).collect())
        });
        let sets = match &shaped {
            Some(s) => vec![(s, true)],
            None => vec![(&self.brow_roots, false), (&self.full_brow_roots, true)],
        };
        let full = if shaped.is_some() { 1.0 } else { full };
        for (k, roots, is_full) in sets.iter().flat_map(|(r, f)| [(0, &r[0], *f), (1, &r[1], *f)]) {
            let side = eyes[k].side;
            for (j, r) in roots.iter().enumerate() {
                if (rand01(params.seed ^ 0x53, j as u32 + 9000 * k as u32) < full) != is_full {
                    continue;
                }
                if !is_full && r.rand > weight.min(1.0) * 0.98 + 0.02 && params.sex_spectrum < 0.5 {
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
                let up = (1.0 - smoothstep(0.04, 0.35, t)) * 0.5 + 0.3
                    - smoothstep(0.6, 1.0, t) * 0.55;
                let jitter = (rand01(params.seed ^ 0x51, j as u32 + 9000 * k as u32) - 0.5) * 0.5;
                let dir_world = if is_full {
                    // Upright at the head, then combed out: the lower hairs
                    // rise, the upper ones lie flat, and the tail points down.
                    let body = 0.75 - 0.8 * r.across;
                    // Shaped brows start softer, so the inner end has no spikes.
                    let head = if shaped.is_some() { 0.85 } else { 1.35 };
                    let angle = body + (head - body) * (1.0 - smoothstep(0.02, 0.3, t))
                        - 0.55 * smoothstep(0.62, 1.0, t)
                        + 0.35 * jitter;
                    Vec3::new(side * angle.cos(), angle.sin(), 0.0)
                } else {
                    Vec3::new(side * (1.0 - up.abs() * 0.6), up + jitter * 0.4, 0.0)
                };
                let tang = (dir_world - n * dir_world.dot(n)).normalize_or(Vec3::X * side);
                let lift = 0.22;
                let mut l = r.length * (0.85 + 0.3 * params.sex_spectrum);
                if shaped.is_some() {
                    // Short hairs at the inner end and in the tail, so the brow
                    // ends where its shape does.
                    l *= 0.8
                        * (0.75 + 0.25 * smoothstep(0.0, 0.3, t))
                        * (1.0 - 0.5 * smoothstep(0.5, 0.95, t));
                }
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
                    root_width: if shaped.is_some() { 0.00014 - 0.00004 * params.sex_spectrum.clamp(0.0, 1.0) } else if is_full { 0.00011 } else { 0.00007 }
                        * (0.9 + 0.3 * params.sex_spectrum),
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

fn brow_roots(rest_cm: &[Vec3], faces: &[[u32; 3]], eye: &EyeOpening, seed: u32, band: Option<bool>) -> Vec<BrowRoot> {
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
    let wide = band.is_none();
    let full = band.unwrap_or(true);
    let inner_x = if wide { inner_x - 0.35 } else { inner_x };
    let band = BrowBand::new(inner_x, outer_x, top_y, full);
    let density = if full { 420.0 } else { 260.0 };
    let mut out = Vec::new();
    let mut idx = 0u32;
    for f in faces {
        let (a, b, c) = (
            rest_cm[f[0] as usize],
            rest_cm[f[1] as usize],
            rest_cm[f[2] as usize],
        );
        let m = (a + b + c) / 3.0;
        if m.x * s < band.x[0] - 0.35
            || m.x * s > band.x[1] + 0.5
            || m.y < top_y
            || m.y > top_y + 3.0
            || m.z < 8.0
        {
            continue;
        }
        let area = tri_area(a, b, c);
        // ~ 130 hairs per cm^2 at the head of the brow.
        let expect = area * density;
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
            let t = ((p.x * s - band.x[0]) / (band.x[1] - band.x[0])).clamp(-0.1, 1.1);
            if !(0.0..=1.0).contains(&t) {
                continue;
            }
            // The wide set keeps heights in cm; the shape is cut out later.
            let (lo, hi) = if wide { (top_y, top_y + 1.0) } else { band.edges(t) };
            let edge =
                smoothstep(lo - 0.12, lo + 0.12, p.y) * smoothstep(hi + 0.12, hi - 0.12, p.y);
            // Thinner at the edges and the tail, so the brow has soft edges.
            let keep = edge * (1.0 - 0.35 * t) * (0.25 + 0.75 * smoothstep(0.0, 0.22, t));
            let rr = rand01(seed ^ 0x777, idx * 64 + h);
            if !wide && rr > keep {
                continue;
            }
            let length = 0.0062 + 0.0025 * smoothstep(0.0, 0.3, t) + 0.002 * rand01(seed ^ 0x99, idx * 64 + h);
            out.push(BrowRoot {
                tri: *f,
                bary,
                along: t,
                across: if wide { p.y - lo } else { ((p.y - lo) / (hi - lo)).clamp(0.0, 1.0) },
                length,
                rand: rand01(seed ^ 0x4242, idx * 64 + h),
            });
        }
    }
    out
}

/// How far behind shut lids the eyeball lies, metres: lids are a flat sheet
/// where they bend over it, and it may not show through them.
const SUNK: f32 = 0.0025;

fn build_globe(open: &EyeOpening, positions: &[Vec3], look_at: Vec3) -> EyeGlobe {
    let margin: Vec<Vec3> = open
        .upper
        .iter()
        .chain(&open.lower)
        .map(|&i| positions[i as usize])
        .collect();
    let centroid = margin.iter().copied().sum::<Vec3>() / margin.len() as f32;
    // Adult eyeballs barely vary (~24 mm across), so the globe is a constant
    // 12 mm sphere: widening the lid opening shows more eye, it does not
    // grow the iris.
    let radius = 0.012;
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
    // Shut lids leave nothing of the eye to see: it lies flat behind them.
    // Where the upper lid has gone past the lower one the opening faces inward,
    // and that is no opening at all.
    let faces_out = |f: &[u32; 3]| {
        let [a, b, d] = f.map(|i| positions[i as usize]);
        0.5 * (b - a).cross(d - a).dot((centroid - c).normalize_or(Vec3::Z))
    };
    let area: f32 = open.faces.iter().map(|f| faces_out(f).max(0.0)).sum();
    let width = margin.iter().map(|p| p.x).fold(f32::MIN, f32::max) - margin.iter().map(|p| p.x).fold(f32::MAX, f32::min);
    let seen = smoothstep(0.0006, 0.002, area / width.max(1e-6));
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
        let seen = if faces_out(f) > 0.0 { seen } else { 0.0 };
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
                let interior = (u * v * w * 27.0).min(1.0) * seen;
                let rr = r * (1.0 - interior) + radius.max(r) * interior;
                let d = (p - c).normalize_or(Vec3::Z);
                pos.push(c + d * (rr.max((p - c).length() * 0.999) - SUNK * (1.0 - seen)));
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
        pupil_radius: 0.0021,
        positions: pos,
        indices: idx,
        upper_margin: open.upper.iter().map(|&i| positions[i as usize]).collect(),
        lower_margin: open.lower.iter().map(|&i| positions[i as usize]).collect(),
        look: Default::default(),
    }
}

/// Joins a head (from the finest shape space, with real eyes and face) onto
/// another body mesh such as [`crate::detail_mesh::PersonaDetailMesh`]
/// (real toes and fingers) at height `cut_y` on the neck.
///
/// Head vertices come first, so face rigs, eyes, lashes and brows built on
/// the head keep their indices; the body's start at the returned offset.
/// The head keeps its triangles above `cut_y - overlap`; the body keeps its
/// triangles below `cut_y`. Body vertices from `cut_y - 4 * overlap` up are
/// slid onto the head's surface (closest point), fully from
/// `cut_y - 2 * overlap`, so in the overlap band both meshes lie on one
/// surface and the seam can't show. Both meshes are fitted to the same
/// learned body, so the slide is a few millimetres.
#[must_use]
pub fn attach_head(
    head_pos: &[Vec3],
    head_faces: &[[u32; 3]],
    body_pos: &[Vec3],
    body_faces: &[[u32; 3]],
    cut_y: f32,
    overlap: f32,
) -> (Vec<Vec3>, Vec<[u32; 3]>, u32) {
    let off = head_pos.len() as u32;
    let lo = cut_y - overlap;
    let ramp_lo = cut_y - 4.0 * overlap;
    let ramp_hi = cut_y - 2.0 * overlap;
    let mut faces: Vec<[u32; 3]> = head_faces
        .iter()
        .copied()
        .filter(|f| f.iter().all(|&i| head_pos[i as usize].y > lo))
        .collect();
    // Head triangles near the seam, in a coarse grid for closest-point lookups.
    let near: Vec<[Vec3; 3]> = head_faces
        .iter()
        .map(|f| f.map(|i| head_pos[i as usize]))
        .filter(|t| t.iter().any(|p| p.y > ramp_lo - 0.03) && t.iter().any(|p| p.y < cut_y + 0.03))
        .collect();
    let cell = 0.02_f32;
    let key = |p: Vec3| {
        (
            (p.x / cell).floor() as i32,
            (p.y / cell).floor() as i32,
            (p.z / cell).floor() as i32,
        )
    };
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> =
        std::collections::HashMap::new();
    for (ti, t) in near.iter().enumerate() {
        let mn = t[0].min(t[1]).min(t[2]);
        let mx = t[0].max(t[1]).max(t[2]);
        let (a, b) = (key(mn), key(mx));
        for x in a.0..=b.0 {
            for y in a.1..=b.1 {
                for z in a.2..=b.2 {
                    grid.entry((x, y, z)).or_default().push(ti);
                }
            }
        }
    }
    let mut pos = head_pos.to_vec();
    pos.extend(body_pos.iter().map(|&p| {
        if p.y < ramp_lo || p.y > cut_y + 0.03 {
            return p;
        }
        let k = key(p);
        let mut best = (f32::MAX, p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &ti in grid
                        .get(&(k.0 + dx, k.1 + dy, k.2 + dz))
                        .into_iter()
                        .flatten()
                    {
                        let t = near[ti];
                        let q = closest_on_triangle(p, t[0], t[1], t[2]);
                        let d = (q - p).length_squared();
                        if d < best.0 {
                            best = (d, q);
                        }
                    }
                }
            }
        }
        if best.0 == f32::MAX {
            return p;
        }
        let w = ((p.y - ramp_lo) / (ramp_hi - ramp_lo)).clamp(0.0, 1.0);
        p.lerp(best.1, w * w * (3.0 - 2.0 * w))
    }));
    faces.extend(
        body_faces
            .iter()
            .filter(|f| f.iter().any(|&i| body_pos[i as usize].y < cut_y))
            .map(|f| [f[0] + off, f[1] + off, f[2] + off]),
    );
    (pos, faces, off)
}

/// Closest point to `p` on triangle `abc` (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Neck height for [`attach_head`] on a body of height `height_m`: below the
/// jaw and above the collarbones on MHR's proportions.
#[must_use]
pub fn neck_cut_height(height_m: f32) -> f32 {
    height_m * 0.85
}

/// Names of the ready faces, in [`face_preset`] order.
///
/// A spread of adult faces from many places, made with the learned head
/// shape plus [`crate::FaceSculpt`] sliders, skin melanin and iris colour.
/// They are starting points with typical features, not rules: every slider
/// stays free, and any face can wear any skin tone.
pub const FACE_PRESETS: [&str; 22] = [
    "Woman, soft features",
    "Man, classic",
    "Woman, deep brown skin",
    "Man, older, fair",
    "Roman woman",
    "Roman man",
    "Nordic woman",
    "Nordic man",
    "West African woman",
    "East African man",
    "East Asian woman",
    "East Asian man",
    "South Asian woman",
    "Middle Eastern man",
    "Greek woman",
    "Latina woman",
    "Classic beauty, fair",
    "Classic beauty, brunette",
    "German woman",
    "German man",
    "Classic leading man",
    "Classic leading man, dark",
];

/// A ready face: see [`FACE_PRESETS`] for the names (index wraps around).
#[must_use]
pub fn face_preset(index: usize) -> FaceParams {
    let i = index % FACE_PRESETS.len();
    let mut p = FaceParams::default();
    let woman = |p: &mut FaceParams| {
        p.head[0] = -1.6;
        p.head[1] = -1.4;
        p.head[2] = -0.6;
        p.sex_spectrum = 0.0;
        p.hair = crate::scalp_hair::HairStyle::Long;
    };
    let man = |p: &mut FaceParams| {
        p.sex_spectrum = 1.0;
        p.hair = crate::scalp_hair::HairStyle::Short;
    };
    let sculpt = |p: &mut FaceParams, s: &[(&str, f32)]| {
        for &(k, v) in s {
            p.sculpt.set(k, v);
        }
    };
    let dark_hair = Vec3::new(0.012, 0.009, 0.007);
    let brown_hair = Vec3::new(0.03, 0.02, 0.013);
    match i {
        0 => {
            woman(&mut p);
            p.melanin = 0.22;
            p.iris = IrisColour::Hazel;
            p.hair_colour = Vec3::new(0.05, 0.03, 0.017);
        }
        1 => {
            man(&mut p);
            p.melanin = 0.3;
            p.iris = IrisColour::Brown;
            p.age_years = 34.0;
            p.hair_colour = brown_hair;
        }
        2 => {
            woman(&mut p);
            p.head[1] = -1.0;
            p.head[0] = -1.8;
            p.head[2] = -1.0;
            p.melanin = 0.78;
            p.iris = IrisColour::Brown;
            p.age_years = 26.0;
            p.hair_colour = dark_hair;
        }
        3 => {
            man(&mut p);
            p.melanin = 0.12;
            p.iris = IrisColour::Blue;
            p.age_years = 52.0;
            p.hair_colour = Vec3::new(0.09, 0.06, 0.035);
        }
        4 => {
            woman(&mut p);
            p.melanin = 0.3;
            p.iris = IrisColour::Brown;
            p.age_years = 30.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_classic", 1.0),
                    ("nose_bridge_width", -0.6),
                    ("nose_tip_width", -0.5),
                    ("nose_length", 0.1),
                    ("nose_bridge", 0.2),
                    ("chin_projection", 0.3),
                    ("brow_ridge", 0.2),
                    ("lip_fullness", 0.2),
                ],
            );
        }
        5 => {
            man(&mut p);
            p.melanin = 0.34;
            p.iris = IrisColour::Brown;
            p.age_years = 40.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_classic", 1.0),
                    ("nose_bridge_width", -0.4),
                    ("nose_tip_width", -0.4),
                    ("nose_length", 0.2),
                    ("nose_bridge", 0.3),
                    ("jaw_width", 0.6),
                    ("jaw_angle", 0.6),
                    ("chin_projection", 0.5),
                    ("brow_ridge", 0.6),
                    ("eye_depth", 0.3),
                ],
            );
        }
        6 => {
            woman(&mut p);
            p.melanin = 0.04;
            p.iris = IrisColour::Green;
            p.age_years = 27.0;
            p.hair_colour = Vec3::new(0.32, 0.24, 0.12);
            sculpt(
                &mut p,
                &[
                    ("nose_tip_up", 0.5),
                    ("nose_width", -0.3),
                    ("cheekbone_height", 0.6),
                    ("cheekbone_width", 0.4),
                    ("nose_bridge", 0.3),
                    ("lip_fullness", -0.1),
                    ("forehead_height", 0.3),
                ],
            );
        }
        7 => {
            man(&mut p);
            p.melanin = 0.05;
            p.iris = IrisColour::Blue;
            p.age_years = 33.0;
            p.hair_colour = Vec3::new(0.22, 0.15, 0.07);
            sculpt(
                &mut p,
                &[
                    ("jaw_width", 0.8),
                    ("jaw_angle", 0.5),
                    ("brow_ridge", 0.7),
                    ("chin_length", 0.4),
                    ("eye_depth", 0.6),
                    ("nose_bridge", 0.5),
                    ("nose_length", 0.3),
                ],
            );
        }
        8 => {
            woman(&mut p);
            p.melanin = 0.86;
            p.iris = IrisColour::Brown;
            p.age_years = 25.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_width", 0.8),
                    ("nostril_flare", 0.6),
                    ("nose_bridge", -0.5),
                    ("nose_projection", -0.3),
                    ("lip_fullness", 1.0),
                    ("cheekbone_width", 0.3),
                    ("chin_projection", 0.2),
                ],
            );
        }
        9 => {
            man(&mut p);
            p.melanin = 0.92;
            p.iris = IrisColour::Brown;
            p.age_years = 30.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_width", 0.3),
                    ("nose_bridge", 0.2),
                    ("lip_fullness", 0.6),
                    ("chin_length", 0.5),
                    ("cheekbone_height", 0.5),
                    ("forehead_height", 0.4),
                    ("jaw_width", -0.2),
                ],
            );
        }
        10 => {
            woman(&mut p);
            p.melanin = 0.2;
            p.iris = IrisColour::Brown;
            p.age_years = 26.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_bridge", -0.7),
                    ("nose_projection", -0.4),
                    ("eye_depth", -0.8),
                    ("brow_ridge", -0.6),
                    ("cheekbone_width", 0.5),
                    ("eye_tilt", 0.5),
                    ("chin_width", -0.4),
                    ("jaw_width", -0.2),
                    ("nose_width", 0.2),
                ],
            );
        }
        11 => {
            man(&mut p);
            p.melanin = 0.26;
            p.iris = IrisColour::Brown;
            p.age_years = 36.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_bridge", -0.6),
                    ("eye_depth", -0.7),
                    ("brow_ridge", -0.4),
                    ("cheekbone_width", 0.7),
                    ("jaw_width", 0.6),
                    ("eye_tilt", 0.3),
                    ("nose_projection", -0.3),
                ],
            );
        }
        12 => {
            woman(&mut p);
            p.melanin = 0.55;
            p.iris = IrisColour::Brown;
            p.age_years = 29.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("eye_size", 0.5),
                    ("lip_fullness", 0.5),
                    ("nose_length", 0.3),
                    ("nose_tip_up", -0.3),
                    ("brow_height", 0.2),
                    ("nose_bridge", 0.3),
                    ("chin_width", -0.2),
                ],
            );
        }
        13 => {
            man(&mut p);
            p.melanin = 0.4;
            p.iris = IrisColour::Brown;
            p.age_years = 38.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_classic", 0.6),
                    ("nose_length", 0.7),
                    ("nose_projection", 0.5),
                    ("nose_tip_up", -0.4),
                    ("brow_ridge", 0.6),
                    ("eye_depth", 0.5),
                    ("jaw_width", 0.3),
                ],
            );
        }
        14 => {
            woman(&mut p);
            p.melanin = 0.28;
            p.iris = IrisColour::Green;
            p.age_years = 31.0;
            p.hair_colour = brown_hair;
            sculpt(
                &mut p,
                &[
                    ("nose_bridge", 0.9),
                    ("nose_classic", 1.0),
                    ("nose_bridge_width", -0.5),
                    ("nose_length", 0.3),
                    ("chin_projection", 0.35),
                    ("lip_fullness", 0.5),
                    ("brow_ridge", 0.3),
                ],
            );
        }
        16..=21 => {
            // Original idealised faces: symmetric, lean, fine straight noses,
            // high cheekbones, clean jaws. Built from our sliders, not from
            // any real person.
            let fine_nose: &[(&str, f32)] = &[
                ("nose_bridge_width", -0.9),
                ("nose_tip_width", -0.8),
                ("nose_width", -0.5),
                ("nostril_flare", -0.3),
                ("nose_bridge", 0.5),
            ];
            match i {
                16 => {
                    woman(&mut p);
                    p.head[0] = -2.3;
                    p.head[1] = -1.4;
                    p.head[12] = -1.0;
                    p.melanin = 0.06;
                    p.iris = IrisColour::Blue;
                    p.age_years = 24.0;
                    p.hair_colour = Vec3::new(0.36, 0.27, 0.13);
                    sculpt(&mut p, fine_nose);
                    sculpt(
                        &mut p,
                        &[
                            ("nose_tip_up", 0.35),
                            ("cheekbone_height", 0.9),
                            ("cheekbone_width", 0.3),
                            ("cheek_fullness", -0.25),
                            ("face_width", -0.5),
                            ("jaw_width", -0.4),
                            ("chin_width", -0.3),
                            ("eye_size", 0.4),
                            ("eye_tilt", 0.35),
                            ("lip_fullness", 0.6),
                            ("upper_lip_ratio", 0.2),
                        ],
                    );
                }
                17 => {
                    woman(&mut p);
                    p.head[0] = -2.1;
                    p.head[1] = -1.6;
                    p.head[4] = -1.0;
                    p.melanin = 0.18;
                    p.iris = IrisColour::Green;
                    p.age_years = 27.0;
                    p.hair_colour = Vec3::new(0.035, 0.02, 0.012);
                    sculpt(&mut p, fine_nose);
                    sculpt(
                        &mut p,
                        &[
                            ("nose_tip_up", 0.15),
                            ("cheekbone_height", 1.0),
                            ("cheekbone_width", 0.3),
                            ("cheek_fullness", -0.25),
                            ("face_width", -0.4),
                            ("jaw_angle", 0.3),
                            ("jaw_width", -0.2),
                            ("chin_projection", 0.3),
                            ("eye_tilt", 0.4),
                            ("brow_height", 0.2),
                            ("lip_fullness", 0.8),
                        ],
                    );
                }
                18 => {
                    woman(&mut p);
                    p.head[0] = -2.0;
                    p.head[4] = -1.2;
                    p.melanin = 0.07;
                    p.iris = IrisColour::Blue;
                    p.age_years = 29.0;
                    p.hair_colour = Vec3::new(0.2, 0.13, 0.06);
                    sculpt(
                        &mut p,
                        &[
                            ("nose_bridge_width", -0.6),
                            ("nose_tip_width", -0.5),
                            ("nose_bridge", 0.7),
                            ("nose_length", 0.35),
                            ("cheekbone_height", 0.7),
                            ("cheekbone_width", 0.3),
                            ("cheek_fullness", -0.25),
                            ("chin_projection", 0.4),
                            ("chin_length", 0.3),
                            ("eye_depth", 0.4),
                            ("brow_ridge", 0.2),
                            ("forehead_height", 0.3),
                            ("face_width", -0.2),
                        ],
                    );
                }
                19 => {
                    man(&mut p);
                    p.head[0] = -0.4;
                    p.head[1] = -0.6;
                    p.head[4] = -1.4;
                    p.melanin = 0.07;
                    p.iris = IrisColour::Blue;
                    p.age_years = 35.0;
                    p.hair_colour = Vec3::new(0.18, 0.12, 0.06);
                    sculpt(
                        &mut p,
                        &[
                            ("nose_bridge_width", -0.4),
                            ("nose_tip_width", -0.4),
                            ("nose_bridge", 0.8),
                            ("nose_length", 0.4),
                            ("jaw_angle", 0.9),
                            ("jaw_width", 0.4),
                            ("chin_projection", 0.6),
                            ("chin_length", 0.4),
                            ("brow_ridge", 0.8),
                            ("eye_depth", 0.7),
                            ("cheekbone_height", 0.6),
                            ("cheek_fullness", -0.25),
                            ("face_width", -0.3),
                        ],
                    );
                }
                20 => {
                    man(&mut p);
                    p.head[0] = -0.6;
                    p.head[1] = -1.2;
                    p.head[12] = -0.8;
                    p.melanin = 0.16;
                    p.iris = IrisColour::Hazel;
                    p.age_years = 26.0;
                    p.hair_colour = Vec3::new(0.05, 0.03, 0.017);
                    sculpt(&mut p, fine_nose);
                    sculpt(
                        &mut p,
                        &[
                            ("cheekbone_height", 1.0),
                            ("cheekbone_width", 0.3),
                            ("cheek_fullness", -0.25),
                            ("face_width", -0.5),
                            ("jaw_angle", 1.0),
                            ("jaw_width", 0.3),
                            ("chin_projection", 0.5),
                            ("chin_width", 0.3),
                            ("brow_ridge", 0.5),
                            ("eye_depth", 0.5),
                            ("lip_fullness", 0.4),
                        ],
                    );
                }
                _ => {
                    man(&mut p);
                    p.head[0] = -0.6;
                    p.head[1] = -1.0;
                    p.head[4] = -1.0;
                    p.melanin = 0.32;
                    p.iris = IrisColour::Brown;
                    p.age_years = 30.0;
                    p.hair_colour = dark_hair;
                    sculpt(&mut p, fine_nose);
                    sculpt(
                        &mut p,
                        &[
                            ("cheekbone_height", 0.9),
                            ("cheekbone_width", 0.3),
                            ("cheek_fullness", -0.25),
                            ("face_width", -0.4),
                            ("jaw_angle", 0.9),
                            ("chin_projection", 0.4),
                            ("brow_ridge", 0.6),
                            ("eye_depth", 0.6),
                            ("eye_tilt", 0.2),
                            ("lip_fullness", 0.5),
                        ],
                    );
                }
            }
        }
        _ => {
            woman(&mut p);
            p.melanin = 0.45;
            p.iris = IrisColour::Brown;
            p.age_years = 28.0;
            p.hair_colour = dark_hair;
            sculpt(
                &mut p,
                &[
                    ("cheekbone_height", 0.5),
                    ("cheekbone_width", 0.3),
                    ("lip_fullness", 0.7),
                    ("nose_width", 0.25),
                    ("nose_tip_up", 0.2),
                    ("eye_size", 0.3),
                ],
            );
        }
    }
    p.freckles = match i {
        6 => 0.55,
        16 => 0.3,
        3 | 7 => 0.25,
        _ => 0.0,
    };
    {
        use crate::scalp_hair::HairStyle as H;
        match i {
            0 | 16 | 17 => p.hair = H::LongWavy,
            2 | 8 => p.hair = H::Coily,
            9 => p.hair = H::Buzz,
            10 | 14 => p.hair = H::Bob,
            _ => {}
        }
    }
    p.seed = 11 + i as u32 * 101;
    // Each face from 4 on also gets its own small mix of the finer learned
    // head components, so no two share a skull.
    if (4..16).contains(&i) {
        for k in 3..12 {
            p.head[k] += (rand01(900 + i as u32, k as u32) - 0.5) * 1.6;
        }
    }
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
    fn closest_point_on_triangle() {
        let (a, b, c) = (Vec3::ZERO, Vec3::X, Vec3::Y);
        assert!(
            (closest_on_triangle(Vec3::new(0.2, 0.2, 1.0), a, b, c) - Vec3::new(0.2, 0.2, 0.0))
                .length()
                < 1e-6
        );
        assert!((closest_on_triangle(Vec3::new(-1.0, -1.0, 0.0), a, b, c) - a).length() < 1e-6);
        assert!(
            (closest_on_triangle(Vec3::new(1.0, 1.0, 0.0), a, b, c) - Vec3::new(0.5, 0.5, 0.0))
                .length()
                < 1e-6
        );
    }

    #[test]
    fn hash_is_spread() {
        let m: f32 = (0..1000).map(|i| rand01(3, i)).sum::<f32>() / 1000.0;
        assert!((m - 0.5).abs() < 0.05);
    }
}
