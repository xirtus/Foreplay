//! Teeth, gums, tongue and the mouth cavity, built procedurally (our own
//! geometry, no scanned data) in the MHR mean head frame and carried by the
//! evaluated head: the upper arch follows the skull, the lower arch, tongue
//! and floor of the mouth follow the jaw.
//!
//! The MHR head has no mouth interior (the lips meet at a seam), so when the
//! jaw opens or the lips part the viewer would see the back faces of the
//! head. [`MouthRig`] fills that with a dark, wet cavity and two dental
//! arches sized from adult tooth tables (mesiodistal widths, crown heights;
//! named GUESS where we picked a value by eye).
//!
//! Units: rest geometry in cm on the MHR mean; posed output in metres like
//! [`crate::face_space::FaceRig::evaluate`].

use bevy_math::{Vec2, Vec3};
use foreplay_people::FaceMuscles;

use crate::person_looks::TeethLook;

/// Surface kind of a mouth triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouthMaterial {
    /// Tooth crown (enamel over dentine).
    Enamel,
    /// Gingiva.
    Gum,
    /// Tongue.
    Tongue,
    /// Inside of the cheeks, palate and floor of the mouth.
    Cavity,
}

/// A posed mouth interior.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MouthMesh {
    /// Posed positions, metres.
    pub positions: Vec<Vec3>,
    /// Smooth normals (cavity normals face into the mouth).
    pub normals: Vec<Vec3>,
    /// Rest positions on the mean head, cm (for depth and noise).
    pub rest_cm: Vec<Vec3>,
    /// Triangles.
    pub indices: Vec<[u32; 3]>,
    /// Material per triangle.
    pub material: Vec<MouthMaterial>,
    /// 0 at the incisal edge .. 1 at the gum line, per vertex (enamel only):
    /// the edge is thin and translucent.
    pub edge: Vec<f32>,
}

/// Front of the lower gum on the mean head, cm.
const LOWER_FRONT_CM: Vec3 = Vec3::new(0.0, STOMION_CM.y - 0.6, STOMION_CM.z);

/// What the chin's shape adds to the jaw on a calm face.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Seat {
    angle: f32,
    /// Lower arch from the upper one, rest cm.
    off: Vec3,
    /// Both arches up, rest cm.
    rise: f32,
}

/// Rest mouth geometry plus the anchors that carry it.
#[derive(Debug, Clone, PartialEq)]
pub struct MouthRig {
    rest: MouthMesh,
    /// See [`MouthRig::seated`].
    seat: Seat,
    /// 1 = follows the jaw, 0 = follows the skull, per vertex.
    jaw: Vec<f32>,
    upper_anchor: Vec<u32>,
    lower_anchor: Vec<u32>,
    /// Gum a smile may show, cm.
    gum_shown: f32,
}

/// Lip contact point on the MHR mean (cm).
pub const STOMION_CM: Vec3 = Vec3::new(0.0, 155.73, 13.6);

/// How much higher than the jaw would take it the tongue stays, wide open.
/// GUESS, judged by eye.
const TONGUE_STAYS_CM: f32 = 0.9;

/// Middle of the resting tongue's tip.
const TONGUE_TIP_CM: Vec3 = Vec3::new(0.0, 155.0, 12.0);
/// Where that is when the tip lies on the ridge behind the upper front teeth.
/// GUESS, judged by eye.
const RIDGE_CM: Vec3 = Vec3::new(0.0, 156.1, 12.0);

/// Overall tooth size: slightly above the textbook means, which read small
/// in a smile next to full lips. GUESS, judged by eye.
const TOOTH_SCALE: f32 = 0.92;

#[derive(Clone, Copy)]
struct ToothSpec {
    /// Mesiodistal width, cm.
    width: f32,
    /// Visible crown height, cm.
    height: f32,
    /// Labio-lingual depth at the neck, cm.
    depth: f32,
    /// 0 incisor (blade), 1 canine (point), 2 premolar/molar (table).
    form: u8,
}

const fn tooth(width: f32, height: f32, depth: f32, form: u8) -> ToothSpec {
    ToothSpec {
        width,
        height,
        depth,
        form,
    }
}

// Adult permanent teeth, central incisor to second molar. Widths are the
// usual textbook means; heights are the crown part shown above the gum.
const UPPER: [ToothSpec; 7] = [
    tooth(0.86, 0.88, 0.70, 0),
    tooth(0.66, 0.76, 0.62, 0),
    tooth(0.76, 0.86, 0.80, 1),
    tooth(0.70, 0.74, 0.90, 2),
    tooth(0.67, 0.70, 0.90, 2),
    tooth(1.00, 0.64, 1.10, 2),
    tooth(0.90, 0.60, 1.05, 2),
];
const LOWER: [ToothSpec; 7] = [
    tooth(0.54, 0.80, 0.58, 0),
    tooth(0.59, 0.82, 0.60, 0),
    tooth(0.69, 0.88, 0.75, 1),
    tooth(0.70, 0.74, 0.78, 2),
    tooth(0.71, 0.72, 0.82, 2),
    tooth(1.10, 0.66, 1.05, 2),
    tooth(1.05, 0.62, 1.00, 2),
];

// Arch centre lines (x, z) in cm, midline to second molar. GUESS: shaped by
// eye to a typical parabolic adult arch (intercanine width ~3.3 cm upper);
// upper incisors' labial face ~1.1 cm behind the front of the upper lip.
const UPPER_ARCH: [Vec2; 8] = [
    Vec2::new(0.0, 12.80),
    Vec2::new(0.45, 12.70),
    Vec2::new(1.1, 12.40),
    Vec2::new(1.6, 11.95),
    Vec2::new(2.0, 11.35),
    Vec2::new(2.25, 10.75),
    Vec2::new(2.45, 9.95),
    Vec2::new(2.6, 9.05),
];
const LOWER_ARCH: [Vec2; 8] = [
    Vec2::new(0.0, 12.45),
    Vec2::new(0.4, 12.35),
    Vec2::new(0.95, 12.10),
    Vec2::new(1.45, 11.65),
    Vec2::new(1.85, 11.10),
    Vec2::new(2.15, 10.45),
    Vec2::new(2.35, 9.65),
    Vec2::new(2.5, 8.75),
];

/// Incisal edge / occlusal height per tooth (cm on the mean), front to back:
/// the occlusal plane rises slightly toward the molars.
const UPPER_EDGE_Y: [f32; 7] = [155.63, 155.67, 155.71, 155.78, 155.82, 155.86, 155.9];
const LOWER_EDGE_Y: [f32; 7] = [155.75, 155.75, 155.78, 155.8, 155.83, 155.86, 155.9];

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Dense arch polyline with cumulative arc length.
fn arch_samples(ctrl: &[Vec2]) -> Vec<(Vec2, f32)> {
    let n = ctrl.len();
    let at = |i: isize| ctrl[i.clamp(0, n as isize - 1) as usize];
    let mut pts = Vec::new();
    for i in 0..n as isize - 1 {
        let (p0, p1, p2, p3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        // Mirror across the midline for the first segment so the arch is smooth at x = 0.
        let p0 = if i == 0 { Vec2::new(-p2.x, p2.y) } else { p0 };
        for k in 0..16 {
            let t = k as f32 / 16.0;
            let (t2, t3) = (t * t, t * t * t);
            pts.push(
                0.5 * ((2.0 * p1)
                    + (p2 - p0) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3),
            );
        }
    }
    pts.push(ctrl[n - 1]);
    let mut s = 0.0;
    let mut out = Vec::with_capacity(pts.len());
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            s += (*p - pts[i - 1]).length();
        }
        out.push((*p, s));
    }
    out
}

/// Point and unit tangent (toward the back) at arc length `s`, extrapolating past the end.
fn arch_at(arch: &[(Vec2, f32)], s: f32) -> (Vec2, Vec2) {
    let i = arch.partition_point(|a| a.1 < s).clamp(1, arch.len() - 1);
    let (a, b) = (arch[i - 1], arch[i]);
    let tan = (b.0 - a.0).normalize_or(Vec2::Y);
    let t = (s - a.1) / (b.1 - a.1).max(1e-6);
    (a.0 + (b.0 - a.0) * t, tan)
}

/// How one crown differs from the textbook one of its kind.
#[derive(Clone, Copy, Default)]
struct Own {
    /// Rounder (above 0) or squarer corners.
    corners: f32,
    /// Sharper or blunter canine.
    point: f32,
    /// Turned about its own axis, radians.
    turn: f32,
    /// Out of the arch, and down from its edge, cm.
    out: f32,
    drop: f32,
}

impl Own {
    fn of(look: &TeethLook, k: usize, upper: bool, side: f32) -> Self {
        // Front teeth are the ones that run out of room, the lower ones most.
        let room = [1.0, 1.0, 0.8, 0.45, 0.3, 0.1, 0.1][k] * if upper { 0.8 } else { 1.0 };
        let id = (k as u32) * 4 + u32::from(upper) * 2 + u32::from(side > 0.0);
        let r = |n: u32| {
            let mut x = (id * 3 + n).wrapping_mul(0x9e37_79b9)
                ^ look.seed.wrapping_mul(0x85eb_ca6b)
                ^ 0x5bd1;
            x ^= x >> 15;
            x = x.wrapping_mul(0x2c1b_3c6d);
            (x ^ (x >> 12)) as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        let c = look.crooked * room;
        Self {
            corners: look.corners - 1.2 * look.worn,
            point: look.canine_point - 1.2 * look.worn,
            turn: 0.55 * c * r(0),
            out: 0.13 * c * r(1),
            drop: 0.08 * c * r(2),
        }
    }
}

/// The two arches of someone's teeth.
struct Arches {
    specs: [[ToothSpec; 7]; 2],
    ctrl: [[Vec2; 8]; 2],
    edges: [[f32; 7]; 2],
}

impl Arches {
    fn of(l: &TeethLook) -> Self {
        let mut a = Self {
            specs: [UPPER, LOWER],
            ctrl: [UPPER_ARCH, LOWER_ARCH],
            edges: [UPPER_EDGE_Y, LOWER_EDGE_Y],
        };
        for row in 0..2 {
            let upper = row == 0;
            // Down for the upper teeth, up for the lower ones.
            let on = if upper { -1.0 } else { 1.0 };
            for (k, (s, edge)) in a.specs[row].iter_mut().zip(&mut a.edges[row]).enumerate() {
                let all = 1.0 + 0.12 * l.size;
                let mine = if !upper {
                    0.0
                } else {
                    [0.17 * l.front, 0.22 * l.beside, 0.0, 0.0, 0.0, 0.0, 0.0][k]
                };
                s.width *= all * (1.0 + 0.13 * l.width) * (1.0 + mine);
                let was = s.height;
                s.height *= all * (1.0 + 0.20 * l.length) * (1.0 + 0.7 * mine);
                // Longer teeth come out of the gum as well as over the lip.
                *edge += on * 0.55 * (s.height - was) * TOOTH_SCALE;
                if s.form == 1 {
                    let more = 0.17 * l.canine_length;
                    s.height += more;
                    *edge += on * more * TOOTH_SCALE;
                }
                let worn = [0.17, 0.12, 0.17, 0.09, 0.07, 0.06, 0.06][k] * l.worn;
                s.height -= worn;
                *edge -= on * worn * TOOTH_SCALE;
                *edge += on * 0.09 * l.overbite * [1.0, 1.0, 0.7, 0.3, 0.0, 0.0, 0.0][k];
                if upper {
                    // The gum itself reaches lower over the crowns.
                    s.height *= 1.0 - 0.16 * l.gum_show.max(0.0);
                }
            }
            for (p, front) in a.ctrl[row]
                .iter_mut()
                .zip([1.0, 1.0, 0.85, 0.6, 0.35, 0.15, 0.0, 0.0])
            {
                p.x *= 1.0 + 0.10 * l.arch_width;
                if upper {
                    p.y += front * l.overjet * if l.overjet > 0.0 { 0.22 } else { 0.48 };
                }
            }
        }
        a
    }
}

struct Builder {
    m: MouthMesh,
    jaw: Vec<f32>,
}

impl Builder {
    fn vert(&mut self, p: Vec3, jaw: f32, edge: f32) -> u32 {
        self.m.rest_cm.push(p);
        self.jaw.push(jaw);
        self.m.edge.push(edge);
        (self.m.rest_cm.len() - 1) as u32
    }
    fn tri(&mut self, t: [u32; 3], mat: MouthMaterial) {
        self.m.indices.push(t);
        self.m.material.push(mat);
    }
    /// Quad strip between two rows of vertex ids.
    fn strip(&mut self, a: &[u32], b: &[u32], mat: MouthMaterial, closed: bool) {
        let n = a.len();
        let segs = if closed { n } else { n - 1 };
        for i in 0..segs {
            let j = (i + 1) % n;
            self.tri([a[i], b[i], b[j]], mat);
            self.tri([a[i], b[j], a[j]], mat);
        }
    }

    /// One crown. `side` = +1 right half (x > 0), -1 left.
    fn tooth(
        &mut self,
        spec: &ToothSpec,
        centre: Vec2,
        tan: Vec2,
        edge_y: f32,
        upper: bool,
        side: f32,
        own: Own,
    ) {
        const RING: usize = 20;
        const ROWS: usize = 8;
        let jaw = if upper { 0.0 } else { 1.0 };
        let t3 = Vec3::new(tan.x * side, 0.0, tan.y);
        // Labial (outward) normal of the arch.
        let n3 = Vec3::new(tan.y * side, 0.0, -tan.x).normalize_or(Vec3::Z);
        let n3 = if n3.dot(Vec3::new(centre.x * side, 0.0, centre.y - 9.0)) < 0.0 {
            -n3
        } else {
            n3
        };
        let dir = if upper { 1.0 } else { -1.0 };
        let edge_y = edge_y - dir * own.drop;
        let mut c3 = Vec3::new(centre.x * side, edge_y, centre.y);
        let (mut t3, mut n3) = (t3, n3);
        if own.turn != 0.0 || own.out != 0.0 {
            c3 += n3 * own.out;
            let (s, c) = own.turn.sin_cos();
            (t3, n3) = (t3 * c + n3 * s, n3 * c - t3 * s);
        }
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(ROWS + 1);
        for r in 0..=ROWS {
            // v = 0 at the gum line (cervix), 1 at the incisal edge / cusp tips.
            let v = r as f32 / ROWS as f32;
            let y = edge_y + dir * (spec.height * TOOTH_SCALE) * (1.0 - v);
            let bulge = 0.93 + 0.07 * (std::f32::consts::PI * (0.25 + 0.6 * v)).sin();
            let (mut a, b) = match spec.form {
                // Incisors: a blade, thin toward the edge.
                0 => (
                    0.5 * (spec.width * TOOTH_SCALE) * bulge,
                    0.5 * spec.depth * (1.0 - 0.8 * v.powf(1.4)) + 0.025,
                ),
                // Canine: tapers to a point.
                1 => (
                    0.5 * (spec.width * TOOTH_SCALE)
                        * bulge
                        * (1.0 - 0.55 * (1.0 + 0.45 * own.point) * v * v),
                    0.5 * spec.depth * (1.0 - 0.6 * v.powf(1.6)) + 0.03,
                ),
                _ => (
                    0.5 * (spec.width * TOOTH_SCALE) * bulge,
                    0.5 * spec.depth * (1.0 - 0.25 * v * v),
                ),
            };
            // A touch wider than the arch slot so neighbours touch (no dark
            // gaps against the dark mouth behind).
            a *= 1.06;
            // Front silhouette: narrower at the neck, rounded incisal corners,
            // so crowns read as teeth, not blocks (Andreas 12-19: "caveman").
            let neck = 0.88 + 0.12 * smooth01(v / 0.5);
            let corner = if spec.form == 0 { 1.0 - 0.15 * (1.0 + own.corners).max(0.0) * smooth01((v - 0.72) / 0.28).powi(2) } else { 1.0 };
            a *= neck * corner;
            // Upper incisor crowns tip forward toward the edge.
            let lean = match (upper, spec.form) {
                (true, 0) => 0.14,
                (_, 0) | (_, 1) => 0.07,
                _ => 0.0,
            } * v;
            let mut ring = Vec::with_capacity(RING);
            for k in 0..RING {
                let phi = k as f32 / RING as f32 * std::f32::consts::TAU;
                let (c, s) = (phi.cos(), phi.sin());
                // Softly squarish superellipse cross-section.
                let e = 2.0 / (2.8 + 0.8 * v);
                let px = a * c.signum() * c.abs().powf(e);
                let pz = b * s.signum() * s.abs().powf(e);
                let p = Vec3::new(c3.x, y, c3.z) + t3 * px + n3 * (pz + lean);
                ring.push(self.vert(p, jaw, 1.0 - v));
            }
            rows.push(ring);
        }
        for r in 0..ROWS {
            let (a, b) = (rows[r].clone(), rows[r + 1].clone());
            self.strip(&a, &b, MouthMaterial::Enamel, true);
        }
        // Rounded cap over the edge / occlusal table.
        let last = rows[ROWS].clone();
        let mut cap = Vec3::ZERO;
        for &i in &last {
            cap += self.m.rest_cm[i as usize];
        }
        cap /= last.len() as f32;
        let tip = self.vert(cap - Vec3::Y * dir * 0.01, jaw, 0.0);
        for k in 0..RING {
            self.tri([last[k], tip, last[(k + 1) % RING]], MouthMaterial::Enamel);
        }
    }

    /// One dental arch with its gum band; returns nothing, fills the mesh.
    fn arch(
        &mut self,
        specs: &[ToothSpec; 7],
        ctrl: &[Vec2],
        edges: &[f32; 7],
        upper: bool,
        look: &TeethLook,
    ) {
        let arch = arch_samples(ctrl);
        let mut centres = Vec::new();
        // Half of the gap in the middle belongs to each side.
        let mut s = if upper {
            0.12 * look.gap
        } else {
            0.05 * look.gap
        };
        for spec in specs {
            centres.push(s + (spec.width * TOOTH_SCALE) * 0.5);
            s += spec.width * TOOTH_SCALE + 0.09 * look.spacing;
        }
        for side in [1.0_f32, -1.0] {
            for (k, spec) in specs.iter().enumerate() {
                let (c, tan) = arch_at(&arch, centres[k]);
                self.tooth(
                    spec,
                    c,
                    tan,
                    edges[k],
                    upper,
                    side,
                    Own::of(look, k, upper, side),
                );
            }
        }
        // Gum band along the arch, both halves in one strip (left end -> right end).
        let jaw = if upper { 0.0 } else { 1.0 };
        let dir = if upper { 1.0 } else { -1.0 };
        let end = s;
        let steps = 70usize;
        let mut rows: [Vec<u32>; 4] = Default::default();
        for i in 0..=steps {
            let u = -1.0 + 2.0 * i as f32 / steps as f32;
            let side = if u < 0.0 { -1.0 } else { 1.0 };
            let sa = u.abs() * end;
            let (c, tan) = arch_at(&arch, sa);
            // Which tooth, and how close to the gap between teeth (papilla).
            let kk = centres
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - sa).abs().total_cmp(&(b.1 - sa).abs()))
                .map_or(0, |(j, _)| j);
            let spec = &specs[kk];
            let off = ((sa - centres[kk]) / ((spec.width * TOOTH_SCALE) * 0.5)).clamp(-1.0, 1.0);
            let papilla = off.abs().powi(5);
            let cerv = edges[kk] + dir * (spec.height * TOOTH_SCALE);
            let n3 = {
                let n = Vec3::new(tan.y * side, 0.0, -tan.x);
                let out = Vec3::new(c.x * side, 0.0, c.y - 9.0);
                if n.dot(out) < 0.0 { -n } else { n }
            }
            .normalize_or(Vec3::Z);
            let base = Vec3::new(c.x * side, 0.0, c.y);
            let b = 0.5 * spec.depth;
            // Rows: lingual margin, labial margin (scalloped), attached gum, vestibule fold.
            let pts = [
                base - n3 * (b + 0.04) + Vec3::Y * (cerv - dir * 0.08 * papilla + dir * 0.05),
                base + n3 * (b + 0.035) + Vec3::Y * (cerv - dir * 0.13 * papilla - dir * 0.02),
                base + n3 * (b + 0.1) + Vec3::Y * (cerv + dir * 0.4),
                // Kept shallow: a deeper fold pokes through the upper lip
                // when the lip is raised over it.
                base + n3 * (b + 0.18) + Vec3::Y * (cerv + dir * 0.7),
            ];
            for (r, p) in pts.into_iter().enumerate() {
                let id = self.vert(p, jaw, 1.0);
                rows[r].push(id);
            }
        }
        let [r0, r1, r2, r3] = rows;
        // Margin over the crown necks (lingual to labial), then up into the fold.
        if upper {
            self.strip(&r1, &r0, MouthMaterial::Gum, false);
            self.strip(&r2, &r1, MouthMaterial::Gum, false);
            self.strip(&r3, &r2, MouthMaterial::Gum, false);
        } else {
            self.strip(&r0, &r1, MouthMaterial::Gum, false);
            self.strip(&r1, &r2, MouthMaterial::Gum, false);
            self.strip(&r2, &r3, MouthMaterial::Gum, false);
        }
    }

    /// An ellipsoid patch; `inward` flips winding so normals face the centre.
    #[allow(clippy::too_many_arguments)]
    fn ellipsoid(
        &mut self,
        c: Vec3,
        r: Vec3,
        mat: MouthMaterial,
        inward: bool,
        jaw: impl Fn(Vec3) -> f32,
        shape: impl Fn(Vec3) -> Vec3,
        keep: impl Fn(Vec3) -> bool,
    ) {
        let (nu, nv) = (40usize, 24usize);
        let mut rows = Vec::with_capacity(nv + 1);
        for j in 0..=nv {
            let th = std::f32::consts::PI * j as f32 / nv as f32;
            let mut ring = Vec::with_capacity(nu);
            for i in 0..nu {
                let ph = std::f32::consts::TAU * i as f32 / nu as f32;
                let d = Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
                let p = shape(c + d * r);
                ring.push(self.vert(p, jaw(p), 1.0));
            }
            rows.push(ring);
        }
        let first = self.m.indices.len();
        for j in 0..nv {
            let (a, b) = (rows[j].clone(), rows[j + 1].clone());
            if inward {
                self.strip(&b, &a, mat, true);
            } else {
                self.strip(&a, &b, mat, true);
            }
        }
        // Drop the triangles the caller does not want (e.g. the bag's front,
        // which would otherwise sit in front of the teeth).
        let mut k = first;
        while k < self.m.indices.len() {
            let t = self.m.indices[k];
            let c = t.iter().map(|&i| self.m.rest_cm[i as usize]).sum::<Vec3>() / 3.0;
            if keep(c) {
                k += 1;
            } else {
                self.m.indices.swap_remove(k);
                self.m.material.swap_remove(k);
            }
        }
    }
}

/// Least-squares per-axis scale + translation, optionally with a rotation
/// about X (the jaw hinge), taking rest points (cm) to posed points (m).
/// Per-axis because the body fit scales height and girth differently.
#[derive(Debug, Clone, Copy)]
struct Carry {
    scale: Vec3,
    angle: f32,
    from: Vec3,
    to: Vec3,
}

impl Carry {
    fn fit(rest: &[Vec3], posed: &[Vec3], scale: Option<Vec3>, with_x_rotation: bool) -> Self {
        let n = rest.len().max(1) as f32;
        let from = rest.iter().copied().sum::<Vec3>() / n;
        let to = posed.iter().copied().sum::<Vec3>() / n;
        let scale = scale.unwrap_or_else(|| {
            let a: Vec3 = rest.iter().map(|p| (*p - from) * (*p - from)).sum();
            let b: Vec3 = posed.iter().map(|p| (*p - to) * (*p - to)).sum();
            (b / a.max(Vec3::splat(1e-12))).map(f32::sqrt)
        });
        let angle = if with_x_rotation {
            let (mut cross, mut dot) = (0.0_f32, 0.0_f32);
            for (a, b) in rest.iter().zip(posed) {
                let a = Vec2::new((a.y - from.y) * scale.y, (a.z - from.z) * scale.z);
                let b = Vec2::new(b.y - to.y, b.z - to.z);
                cross += a.perp_dot(b);
                dot += a.dot(b);
            }
            cross.atan2(dot)
        } else {
            0.0
        };
        Self {
            scale,
            angle,
            from,
            to,
        }
    }
    fn apply(&self, p: Vec3) -> Vec3 {
        let d = (p - self.from) * self.scale;
        let (s, c) = self.angle.sin_cos();
        self.to + Vec3::new(d.x, c * d.y - s * d.z, s * d.y + c * d.z)
    }
}

/// A point of the resting tongue (cm) with the tongue put out, 0..1, or drawn
/// back, -1..0.
fn tongue_put_out(p: Vec3, out: f32, side: f32, up: f32, open: f32) -> Vec3 {
    // Longer toward the tip, and no thicker than fits between the teeth.
    let along = smoothstep(7.7, 12.2, p.z);
    let back = (-out).max(0.0);
    let out = out.max(0.0);
    let z = p.z + (3.3 * out - back) * along;
    let over = smoothstep(10.0, 12.4, z);
    let past = (z - 13.6).max(0.0);
    let thin = 1.0 - 0.35 * out * over;
    let y = 155.0 + (p.y - 155.0) * thin + out * (1.55 * over - 0.3 * past * past);
    // The stretched tip would come to a point.
    let x = p.x * (1.0 + 0.5 * out * smoothstep(12.0, 15.0, z));
    // It bends from the root on, most at the tip. Outside the mouth it curls
    // toward the lip it points to.
    let bend = smoothstep(8.6, 12.4 + 3.0 * out, z);
    let past = (z - 13.0).max(0.0);
    let lift = if up > 0.0 {
        // Inside the mouth it rises to the palate: see `MouthRig::pose_tongue`.
        up * (0.15 * out * bend + 0.42 * out * past)
    } else {
        up * (0.3 * bend + 0.5 * out * past)
    };
    // Beside the mouth's floor it has to lift to clear the teeth.
    let lift = lift + 1.6 * side.abs() * open * (1.0 - out) * bend;
    Vec3::new(x + side * bend * (0.8 + 1.2 * out), y + lift, z)
}

impl MouthRig {
    /// Builds the rest mouth for the MHR mean (positions in cm).
    #[must_use]
    pub fn new(mean_cm: &[Vec3]) -> Self {
        Self::with_teeth(mean_cm, &TeethLook::default())
    }

    /// [`MouthRig::new`] with someone's own teeth.
    #[must_use]
    pub fn with_teeth(mean_cm: &[Vec3], look: &TeethLook) -> Self {
        let arches = Arches::of(look);
        let mut b = Builder {
            m: MouthMesh::default(),
            jaw: Vec::new(),
        };
        for (row, upper) in [(0, true), (1, false)] {
            b.arch(
                &arches.specs[row],
                &arches.ctrl[row],
                &arches.edges[row],
                upper,
                look,
            );
        }
        // Tongue: a flattened, slightly pointed ellipsoid on the floor of
        // the mouth, behind the lower incisors.
        b.ellipsoid(
            Vec3::new(0.0, 155.0, 9.95),
            Vec3::new(2.0, 0.55, 2.25),
            MouthMaterial::Tongue,
            false,
            |_| 1.0,
            |p| {
                let front = smoothstep(9.95, 12.2, p.z);
                // Narrower toward the tip, flatter underneath.
                let x = p.x * (1.0 - 0.35 * front);
                let y = if p.y < 155.0 {
                    155.0 - (155.0 - p.y) * 0.7
                } else {
                    p.y
                };
                Vec3::new(x, y, p.z)
            },
            |_| true,
        );
        // Cavity: cheeks, palate and floor, wrapped around both arches and
        // open at the front, where the lips close it.
        b.ellipsoid(
            Vec3::new(0.0, 155.6, 9.85),
            Vec3::new(3.35, 1.9, 3.35),
            MouthMaterial::Cavity,
            true,
            |p| smoothstep(156.2, 155.0, p.y),
            |p| p,
            |c| !(c.z > 11.9 && c.x.abs() < 2.6),
        );
        let pick = |f: &dyn Fn(Vec3) -> bool| -> Vec<u32> {
            mean_cm
                .iter()
                .enumerate()
                .filter(|(_, p)| f(**p))
                .map(|(i, _)| i as u32)
                .step_by(3)
                .collect()
        };
        // Skull: forehead and temples (no expression or nose sculpt moves them).
        let upper_anchor =
            pick(&|p| p.y > 160.5 && p.y < 168.0 && (p.x.abs() > 5.0 || p.y > 165.0) && p.z > 2.0);
        // Jaw: chin and the lower jaw line below the lip.
        let lower_anchor = pick(&|p| p.y > 149.5 && p.y < 153.2 && p.x.abs() < 4.5 && p.z > 9.0);
        Self {
            rest: b.m,
            seat: Seat::default(),
            jaw: b.jaw,
            upper_anchor,
            lower_anchor,
            gum_shown: 0.04 + if look.gum_show > 0.0 { 0.28 } else { 0.10 } * look.gum_show,
        }
    }

    /// Seats the lower teeth against the upper ones on this person's calm head,
    /// so that they part as soon as the jaw opens. The jaw is found from the
    /// skin of the chin, and a long, short or sloping chin misplaces it.
    #[must_use]
    pub fn seated(mut self, mean_cm: &[Vec3], calm_m: &[Vec3]) -> Self {
        const BELOW: f32 = 0.4;
        self.seat = Seat::default();
        let (mut up, mut low) = self.arches(mean_cm, calm_m);
        // The upper teeth end a little below where the lips meet, wherever this
        // mouth sits.
        let near = |p: &Vec3| p.distance_squared(STOMION_CM);
        let lips = mean_cm.iter().zip(calm_m).min_by(|(a, _), (b, _)| near(a).total_cmp(&near(b)));
        let rise = lips.map_or(0.0, |(rest, p)| (p.y - up.apply(*rest).y) / up.scale.y);
        let rise = (rise - BELOW).clamp(-1.0, 1.0);
        up.to.y += rise * up.scale.y;
        let angle = low.angle;
        low.angle = 0.0;
        let off = low.apply(LOWER_FRONT_CM) - up.apply(LOWER_FRONT_CM);
        self.seat = Seat { angle, off: off / up.scale, rise };
        self
    }

    /// How the skull and the jaw carry the mouth.
    fn arches(&self, mean_cm: &[Vec3], posed_m: &[Vec3]) -> (Carry, Carry) {
        let gather =
            |ids: &[u32], src: &[Vec3]| ids.iter().map(|&i| src[i as usize]).collect::<Vec<_>>();
        let mut up = Carry::fit(
            &gather(&self.upper_anchor, mean_cm),
            &gather(&self.upper_anchor, posed_m),
            None,
            false,
        );
        let mut low = Carry::fit(
            &gather(&self.lower_anchor, mean_cm),
            &gather(&self.lower_anchor, posed_m),
            Some(up.scale),
            true,
        );
        low.angle -= self.seat.angle;
        low.to -= self.seat.off * up.scale;
        up.to.y += self.seat.rise * up.scale.y;
        (up, low)
    }

    /// Carries the mouth onto an evaluated head. `mean_cm` must be the mesh
    /// the rig was built on and `posed_m` the evaluated positions (metres,
    /// same vertex order, before any yaw or placement).
    #[must_use]
    pub fn pose(&self, mean_cm: &[Vec3], posed_m: &[Vec3]) -> MouthMesh {
        self.pose_tongue(mean_cm, posed_m, &FaceMuscles::default())
    }

    /// [`MouthRig::pose`] with the tongue where `m` has it: out over the lower
    /// teeth, to the side, up or down. To come out it needs the mouth open
    /// ([`FaceMuscles::tongue_out`] opens it).
    #[must_use]
    pub fn pose_tongue(&self, mean_cm: &[Vec3], posed_m: &[Vec3], m: &FaceMuscles) -> MouthMesh {
        let out = m.tongue_out.clamp(-1.0, 1.0);
        let open = m.jaw_open.clamp(0.0, 1.0);
        let [side, raise] = [m.tongue_side, m.tongue_up].map(|v| v.clamp(-1.0, 1.0));
        // A tongue that curls up to the ridge gets shorter, but its tip stays
        // behind the teeth.
        let out = if out < 0.0 { out * (1.0 - 0.85 * raise.max(0.0)) } else { out };
        let moved = out != 0.0 || side != 0.0 || raise != 0.0 || open > 0.0;
        let (up, low) = self.arches(mean_cm, posed_m);
        let mut m = self.rest.clone();
        let mut at = m.rest_cm.clone();
        let mut tongue = vec![false; at.len()];
        if moved {
            for (t, k) in m.indices.iter().zip(&m.material) {
                if *k == MouthMaterial::Tongue {
                    t.iter().for_each(|&i| tongue[i as usize] = true);
                }
            }
            for (p, _) in at.iter_mut().zip(&tongue).filter(|(_, tongue)| **tongue) {
                // An open jaw does not take the tongue all the way down: its
                // back stays up and shows over the lower teeth.
                p.y += TONGUE_STAYS_CM * open * (1.0 - out.max(0.0)) * smoothstep(7.8, 10.0, p.z);
                *p = tongue_put_out(*p, out, side, raise, open);
            }
        }
        m.positions = at
            .iter()
            .zip(&self.jaw)
            .map(|(p, &w)| up.apply(*p).lerp(low.apply(*p), w))
            .collect();
        // The jaw is carried by the skin of the chin, which a smile pulls up
        // over the bone. Teeth that already meet cannot close further.
        let front = LOWER_FRONT_CM;
        let through = (low.apply(front).y - up.apply(front).y).max(0.0);
        for (p, &w) in m.positions.iter_mut().zip(&self.jaw) {
            p.y -= through * w;
        }
        let lift = self.gums_behind_lips(mean_cm, posed_m, &m.positions, up.scale.y);
        for (p, &w) in m.positions.iter_mut().zip(&self.jaw) {
            p.y += lift[0] * (1.0 - w) + lift[1] * w;
        }
        if raise > 0.0 && out < 1.0 {
            let back = (-out).max(0.0);
            // From where the tip is now to the ridge, wherever the jaw is.
            let tip = TONGUE_TIP_CM + Vec3::Y * TONGUE_STAYS_CM * open;
            let tip = low.apply(tongue_put_out(tip, out, 0.0, 0.0, open)).y - through + lift[1];
            let rise = (up.apply(RIDGE_CM).y + lift[0] - tip).max(0.0) * raise * (1.0 - out.max(0.0));
            for ((p, at), _) in m.positions.iter_mut().zip(&mut at).zip(&tongue).filter(|(_, tongue)| **tongue) {
                // Its underside stays near the floor, tied there by the
                // frenulum, and is what one sees below the upper teeth.
                let under = smoothstep(155.05, 154.75, at.y);
                let rise = rise * smoothstep(8.6, TONGUE_TIP_CM.z, at.z + back);
                p.y += rise * (1.0 - 0.75 * under);
                // For the light below: the whole front is up in the open.
                at.y += rise / up.scale.y;
            }
        }
        let back = self.behind_lip(mean_cm, posed_m, &m.positions, up.scale.z);
        for p in &mut m.positions {
            p.z += back;
        }
        self.inside_cheeks(mean_cm, posed_m, &mut m, up.scale.x);
        self.behind_chin(mean_cm, posed_m, &mut m, up.scale.z);
        // Light finds the tongue where it is now, not where it rests.
        if moved {
            for (rest, at) in m.rest_cm.iter_mut().zip(&at) {
                let raised = (at.y - rest.y).max(0.0);
                rest.z = rest.z.max(at.z) + 1.2 * raised;
            }
        }
        m.normals = crate::face_space::vertex_normals(&m.positions, &m.indices);
        m
    }

    /// How far to raise the upper arch (>= 0) and lower the lower one (<= 0),
    /// in posed units, so that a smile shows teeth and only a trace of gum.
    /// Lips sit at other heights over the teeth from person to person.
    fn gums_behind_lips(
        &self,
        mean_cm: &[Vec3],
        posed: &[Vec3],
        mouth: &[Vec3],
        cm: f32,
    ) -> [f32; 2] {
        /// The furthest an arch may move (cm).
        const FURTHEST: f32 = 0.4;
        let lip_edge = |rest: Vec3| {
            mean_cm
                .iter()
                .zip(posed)
                .min_by(|(a, _), (b, _)| {
                    a.distance_squared(rest).total_cmp(&b.distance_squared(rest))
                })
                .map(|(_, p)| p.y)
        };
        let upper = lip_edge(STOMION_CM + Vec3::new(0.0, 0.07, 0.45));
        let lower = lip_edge(STOMION_CM + Vec3::new(0.0, -0.07, 0.29));
        let (Some(upper), Some(lower)) = (upper, lower) else {
            return [0.0; 2];
        };
        // Gum lines of the front teeth.
        let mut gum = [f32::MIN, f32::MAX];
        for (t, k) in self.rest.indices.iter().zip(&self.rest.material) {
            if *k != MouthMaterial::Enamel {
                continue;
            }
            for i in t.map(|i| i as usize) {
                if self.rest.rest_cm[i].x.abs() > 0.6 {
                    continue;
                }
                if self.jaw[i] < 0.5 {
                    gum[0] = gum[0].max(mouth[i].y);
                } else {
                    gum[1] = gum[1].min(mouth[i].y);
                }
            }
        }
        [
            (upper - self.gum_shown * cm - gum[0]).clamp(0.0, FURTHEST * cm),
            (lower + self.gum_shown * cm - gum[1]).clamp(-FURTHEST * cm, 0.0),
        ]
    }

    /// Draws the cavity's walls in under the skin of narrow or stretched
    /// cheeks, which they would otherwise come through beside the lips.
    fn inside_cheeks(&self, mean_cm: &[Vec3], posed: &[Vec3], m: &mut MouthMesh, cm: f32) {
        /// Least thickness of cheek and lip over the cavity (cm).
        const CHEEK_CM: f32 = 0.45;
        const STEPS: usize = 48;
        const LAYER_CM: f32 = 0.35;
        let wall: Vec<usize> = {
            let mut is = vec![false; m.positions.len()];
            for (t, k) in m.indices.iter().zip(&m.material) {
                if *k == MouthMaterial::Cavity {
                    t.iter().for_each(|&i| is[i as usize] = true);
                }
            }
            (0..is.len()).filter(|&i| is[i]).collect()
        };
        let Some(low) = wall.iter().map(|&i| m.positions[i].y).reduce(f32::min) else { return };
        let high = wall.iter().map(|&i| m.positions[i].y).fold(low, f32::max);
        let axis = wall.iter().map(|&i| m.positions[i]).sum::<Vec3>() / wall.len() as f32;
        // The front half of the skin around the mouth, by turn and by height.
        let layers = ((high - low) / (LAYER_CM * cm)) as usize + 3;
        let turn = |p: Vec3| {
            let a = (p.x - axis.x).atan2(p.z - axis.z) / std::f32::consts::PI + 0.5;
            (a * STEPS as f32).floor()
        };
        let layer = |p: Vec3| ((p.y - low) / (LAYER_CM * cm) + 1.0).floor();
        let away = |p: Vec3| Vec3::new(p.x - axis.x, 0.0, p.z - axis.z).length();
        let mut room = vec![f32::INFINITY; STEPS * layers];
        for (rest, p) in mean_cm.iter().zip(posed) {
            if rest.z < 8.0 || rest.x.abs() > 7.5 || !(149.0..161.0).contains(&rest.y) {
                continue;
            }
            let (a, y) = (turn(*p), layer(*p));
            if a >= 0.0 && y >= 0.0 && (a as usize) < STEPS && (y as usize) < layers {
                let cell = &mut room[y as usize * STEPS + a as usize];
                *cell = cell.min(away(*p));
            }
        }
        for i in wall {
            let p = m.positions[i];
            let (a, y) = (turn(p) as isize, layer(p) as isize);
            let mut least = f32::INFINITY;
            for dy in -1..=1 {
                for da in -1..=1 {
                    let (a, y) = (a + da, y + dy);
                    if (0..STEPS as isize).contains(&a) && (0..layers as isize).contains(&y) {
                        least = least.min(room[y as usize * STEPS + a as usize]);
                    }
                }
            }
            let (now, most) = (away(p), (least - CHEEK_CM * cm).max(0.5 * cm));
            if now > most {
                let k = most / now;
                m.positions[i].x = axis.x + (p.x - axis.x) * k;
                m.positions[i].z = axis.z + (p.z - axis.z) * k;
            }
        }
    }

    /// How far the mouth must move back (<= 0, in posed units) so that no part
    /// of the upper arch comes through the skin above the lip: faces with a
    /// short or flat upper lip leave less room than the mean one.
    fn behind_lip(&self, mean_cm: &[Vec3], posed: &[Vec3], mouth: &[Vec3], cm: f32) -> f32 {
        let skin: Vec<Vec3> = mean_cm
            .iter()
            .zip(posed)
            .filter(|(m, _)| m.x.abs() < 3.4 && m.y > 156.0 && m.y < 159.4 && m.z > 10.5)
            .map(|(_, p)| *p)
            .collect();
        let reach = (0.3 * cm).powi(2);
        let mut back = 0.0_f32;
        for ((p, rest), jaw) in mouth.iter().zip(&self.rest.rest_cm).zip(&self.jaw) {
            if *jaw > 0.5 || rest.z < 10.0 || rest.y < 156.0 {
                continue;
            }
            let over = skin
                .iter()
                .filter(|s| (s.x - p.x).powi(2) + (s.y - p.y).powi(2) < reach)
                .map(|s| s.z)
                .fold(f32::MIN, f32::max);
            if over > f32::MIN {
                back = back.min(over - 0.25 * cm - p.z);
            }
        }
        back.max(-1.6 * cm)
    }

    /// Keeps the foot of the lower gum under the fold between lip and chin,
    /// which sinks in as the jaw opens wide.
    fn behind_chin(&self, mean_cm: &[Vec3], posed: &[Vec3], m: &mut MouthMesh, cm: f32) {
        /// Least thickness of the skin there (cm).
        const SKIN_CM: f32 = 0.15;
        let skin: Vec<Vec3> = mean_cm
            .iter()
            .zip(posed)
            .filter(|(m, _)| m.x.abs() < 3.4 && (152.0..154.9).contains(&m.y) && m.z > 11.0)
            .map(|(_, p)| *p)
            .collect();
        let reach = (0.3 * cm).powi(2);
        let mut gum = vec![false; m.positions.len()];
        for (t, k) in m.indices.iter().zip(&m.material) {
            if *k == MouthMaterial::Gum {
                t.iter().for_each(|&i| gum[i as usize] = true);
            }
        }
        for ((p, _), _) in (m.positions.iter_mut())
            .zip(&self.rest.rest_cm)
            .zip(self.jaw.iter().zip(&gum))
            .filter(|((_, rest), (jaw, gum))| **gum && **jaw > 0.5 && rest.z > 10.0)
        {
            let over = skin
                .iter()
                .filter(|s| (s.x - p.x).powi(2) + (s.y - p.y).powi(2) < reach)
                .map(|s| s.z)
                .fold(f32::INFINITY, f32::min);
            // Never so far that the gum turns inside out.
            let most = (over - SKIN_CM * cm).max(p.z - 1.0 * cm);
            p.z = p.z.min(most);
        }
    }

    /// The rest mesh (cm), for tests and tools.
    #[must_use]
    pub fn rest(&self) -> &MouthMesh {
        &self.rest
    }
}

/// How deep in the mouth a rest point sits, 0 at the lips .. 1 far back:
/// light from outside barely reaches the back.
#[must_use]
pub fn mouth_depth(rest_cm: Vec3) -> f32 {
    smoothstep(13.5, 8.5, rest_cm.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arches_are_symmetric_and_inside_the_lips() {
        let rig = MouthRig::new(&[]);
        let m = rig.rest();
        let enamel: Vec<Vec3> = m
            .indices
            .iter()
            .zip(&m.material)
            .filter(|(_, k)| **k == MouthMaterial::Enamel)
            .flat_map(|(t, _)| t.map(|i| m.rest_cm[i as usize]))
            .collect();
        assert!(!enamel.is_empty());
        let max_x = enamel.iter().map(|p| p.x).fold(f32::MIN, f32::max);
        let min_x = enamel.iter().map(|p| p.x).fold(f32::MAX, f32::min);
        assert!((max_x + min_x).abs() < 1e-3, "symmetric: {min_x} {max_x}");
        // Molars reach ~2.6-3.2 cm out; the front stays behind the lips (z < 13.4).
        assert!(max_x > 2.4 && max_x < 3.4, "arch half-width {max_x}");
        let front = enamel.iter().map(|p| p.z).fold(f32::MIN, f32::max);
        assert!(front < 13.6 && front > 12.8, "incisor front {front}");
    }

    #[test]
    fn the_lower_gum_stays_under_the_chin() {
        let rig = MouthRig::new(&[]);
        let chin = |z: f32| -> Vec<Vec3> {
            (-34..=34)
                .flat_map(|x| (1520..1549).step_by(2).map(move |y| (x, y)))
                .map(|(x, y)| Vec3::new(x as f32 * 0.1, y as f32 * 0.1, z))
                .collect()
        };
        let gum: std::collections::BTreeSet<usize> = (rig.rest.indices.iter())
            .zip(&rig.rest.material)
            .filter(|(_, k)| **k == MouthMaterial::Gum)
            .flat_map(|(t, _)| t.map(|i| i as usize))
            .filter(|&i| {
                let p = rig.rest.rest_cm[i];
                rig.jaw[i] > 0.5 && p.y < 154.8 && p.y > 152.0 && p.z > 10.0
            })
            .collect();
        let front = gum.iter().map(|&i| rig.rest.rest_cm[i].z).fold(f32::MIN, f32::max);
        let mut m = rig.rest.clone();
        m.positions.clone_from(&rig.rest.rest_cm);
        let free = m.positions.clone();
        rig.behind_chin(&chin(front + 1.0), &chin(front + 1.0), &mut m, 1.0);
        assert_eq!(m.positions, free, "a thick chin leaves it alone");
        rig.behind_chin(&chin(front + 1.0), &chin(front - 0.3), &mut m, 1.0);
        assert!(gum.iter().all(|&i| m.positions[i].z < front - 0.4));
    }

    #[test]
    fn carry_recovers_scale_shift_and_jaw_rotation() {
        let rest = [
            Vec3::new(0.0, 150.0, 13.0),
            Vec3::new(3.0, 151.0, 10.0),
            Vec3::new(-3.0, 151.0, 10.0),
            Vec3::new(0.0, 153.0, 12.0),
        ];
        let truth = Carry {
            scale: Vec3::new(0.0105, 0.0098, 0.0101),
            angle: -0.2,
            from: Vec3::new(0.0, 158.0, 4.0),
            to: Vec3::new(0.01, 1.6, 0.04),
        };
        let posed: Vec<Vec3> = rest.iter().map(|p| truth.apply(*p)).collect();
        let fit = Carry::fit(&rest, &posed, Some(truth.scale), true);
        for (r, p) in rest.iter().zip(&posed) {
            assert!((fit.apply(*r) - *p).length() < 1e-5);
        }
        assert!((fit.angle + 0.2).abs() < 1e-4);
    }

    #[test]
    fn a_tongue_put_out_hangs_over_the_lower_teeth() {
        let tip = tongue_put_out(Vec3::new(0.0, 155.0, 12.2), 1.0, 0.0, 0.0, 0.0);
        assert!(tip.z > 15.0 && tip.y < 155.8, "{tip}");
        // Past the biting edge, near z 13, it lies above the lower teeth.
        let over = tongue_put_out(Vec3::new(0.0, 154.6, 10.9), 1.0, 0.0, 0.0, 0.0);
        assert!(over.y > 155.3, "{over}");
        let root = Vec3::new(0.5, 155.0, 7.7);
        assert!(tongue_put_out(root, 1.0, 0.0, 0.0, 0.0).distance(root) < 1e-3);
        // It points where it is told, from the root on.
        let tip = Vec3::new(0.0, 155.0, 12.2);
        let to = |side, up| tongue_put_out(tip, 1.0, side, up, 0.4);
        assert!(to(1.0, 0.0).x > 1.0 && to(-1.0, 0.0).x < -1.0);
        assert!(to(0.0, 1.0).y > to(0.0, 0.0).y + 1.0 && to(0.0, -1.0).y < to(0.0, 0.0).y - 0.5);
        assert!(tongue_put_out(root, 1.0, 1.0, 1.0, 0.4).distance(root) < 0.1);
    }

    #[test]
    fn the_cavity_stays_under_the_skin_of_narrow_cheeks() {
        // A round lower face, 4 cm to the skin where the mouth is, then 2.9 cm.
        let skin = |r: f32| -> Vec<Vec3> {
            (0..64 * 40)
                .map(|i| {
                    let a = ((i % 64) as f32 / 63.0 - 0.5) * std::f32::consts::PI;
                    Vec3::new(r * a.sin(), 150.0 + (i / 64) as f32 * 0.25, 9.0 + r * a.cos())
                })
                .collect()
        };
        // Only its front half lies under cheek; the back is in the throat.
        let widest = |m: &MouthMesh| {
            m.indices
                .iter()
                .zip(&m.material)
                .filter(|(_, k)| **k == MouthMaterial::Cavity)
                .flat_map(|(t, _)| *t)
                .map(|i| m.positions[i as usize])
                .filter(|p| p.z > 10.0)
                .map(|p| p.x.abs())
                .fold(0.0, f32::max)
        };
        let rig = MouthRig::new(&[]);
        let mut resting = rig.rest().clone();
        resting.positions = resting.rest_cm.clone();
        assert!(widest(&resting) > 2.6, "nothing to pull in");
        let mean = skin(4.2);
        for (r, most) in [(4.2, 3.8), (2.9, 2.6)] {
            let mut m = resting.clone();
            rig.inside_cheeks(&mean, &skin(r), &mut m, 1.0);
            assert!(widest(&m) < most, "{} in cheeks of {r}", widest(&m));
        }
        let mut free = resting.clone();
        rig.inside_cheeks(&skin(4.2), &skin(6.0), &mut free, 1.0);
        assert_eq!(free.positions, resting.positions);
    }

    #[test]
    fn a_seated_jaw_opens_at_once_whatever_the_chin() {
        let grid = |x: f32, y: [f32; 2], z: [f32; 2]| {
            (0..400).map(move |i| {
                let t = |k: i32| (i * k % 97) as f32 / 96.0;
                Vec3::new(
                    x * (2.0 * t(31) - 1.0),
                    y[0] + (y[1] - y[0]) * t(17),
                    z[0] + (z[1] - z[0]) * t(53),
                )
            })
        };
        let mean: Vec<Vec3> =
            grid(6.0, [165.2, 167.8], [3.0, 13.0]).chain(grid(4.0, [149.7, 153.0], [9.5, 13.5])).collect();
        // A chin that sits 1 cm high and juts out, then the jaw 0.5 cm down.
        let head = |down: f32| -> Vec<Vec3> {
            let chin = Vec3::new(0.0, 1.0 - down, 0.4);
            mean.iter().map(|p| if p.y < 160.0 { (*p + chin) * 0.01 } else { *p * 0.01 }).collect()
        };
        let gap = |rig: &MouthRig, down: f32| {
            let (up, low) = rig.arches(&mean, &head(down));
            (up.apply(LOWER_FRONT_CM) - low.apply(LOWER_FRONT_CM)) * 100.0
        };
        let loose = MouthRig::new(&mean);
        assert!(gap(&loose, 0.5).y < -0.4);
        let seated = loose.seated(&mean, &head(0.0));
        assert!(gap(&seated, 0.0).length() < 1e-2);
        assert!((gap(&seated, 0.5).y - 0.5).abs() < 1e-2);
    }
}

/// Smoothstep over 0..1 with clamping.
fn smooth01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
