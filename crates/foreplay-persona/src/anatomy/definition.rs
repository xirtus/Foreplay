// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Muscle definition over the whole body: the sculpted relief of a lean,
//! trained figure (classical statues, athletes).
//!
//! The learned body carries each person's volume, but it is smooth: the
//! shape space was learned from many people, and the grooves between muscles
//! average out. This layer lays the superficial muscles under the skin
//! (pectorals, the six segments of the rectus abdominis, obliques, serratus,
//! deltoids, trapezius, latissimus, erector spinae, glutes, biceps, triceps,
//! forearm groups, the three visible quadriceps heads, adductors, hamstrings,
//! the two heads of the calf, tibialis anterior) and moves each skin vertex
//! toward the union of those muscles. Where two muscles meet, their smooth
//! union dips and the skin follows into a groove: the linea alba, the
//! tendinous lines of the abdomen, the lower edge of the chest, the iliac
//! furrow, the separations of deltoid, biceps and triceps, the teardrop over
//! the knee.
//!
//! Only the relief is kept (the displacement minus its own smoothed version),
//! so the body's measured volume and silhouette stay as they were. Leaner
//! bodies show more, heavier ones less.
//!
//! Every muscle is placed by casting a ray from inside the body to its own
//! skin, from joint landmarks: any body shape gets muscles that sit where its
//! skin is. Placement numbers are our own, from standard adult anatomy;
//! named guesses are marked GUESS.

use bevy_math::{Mat3, Quat, Vec3};

use foreplay_people::body_layers::{MUSCLES, Muscle};

use super::rig::PersonaRig;
use super::tissue::{ellipsoid, smin};

/// How much definition to sculpt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefinitionParams {
    /// Body fat fraction; leaner shows more.
    pub body_fat: f32,
    /// Muscle size multiplier (0.8 .. 1.4).
    pub muscle: f32,
    /// Overall amount (1 = natural for the body fat; 1.5 = marble statue).
    pub amount: f32,
    /// 0 male .. 1 female build (the shape space's sex spectrum reversed):
    /// women's breasts cover the chest muscle and the lower abdomen stays
    /// smooth, with the vertical line of the abdomen instead of a six-pack.
    pub female: f32,
    /// Size of each muscle group, left and right, as in
    /// [`BodyLayers::muscle`](foreplay_people::BodyLayers::muscle).
    pub sizes: [[f32; 2]; MUSCLES],
}

impl Default for DefinitionParams {
    fn default() -> Self {
        Self { body_fat: 0.15, muscle: 1.0, amount: 1.0, female: 0.0, sizes: [[0.0; 2]; MUSCLES] }
    }
}

impl DefinitionParams {
    /// Visibility of the relief, 0..1, from body fat and muscle.
    #[must_use]
    pub fn visibility(&self) -> f32 {
        // GUESS: abs show clearly below ~12 % fat (men) and fade out past
        // ~28 %; muscle size helps a little.
        let lean = 1.0 - ((self.body_fat - 0.08) / 0.22).clamp(0.0, 1.0);
        (0.15 + 0.85 * lean * lean.sqrt()) * self.muscle.clamp(0.6, 1.5).sqrt()
    }
}

/// Body region a vertex belongs to (nearest bone); a muscle only shapes its
/// own region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Region {
    Torso,
    Neck,
    Head,
    UpArm(i8),
    LowArm(i8),
    Hand(i8),
    Thigh(i8),
    Shin(i8),
    Foot(i8),
}

/// One superficial muscle: a flattened ellipsoid under the skin.
#[derive(Debug, Clone, PartialEq)]
pub struct DefinitionMuscle {
    pub name: &'static str,
    pub center: Vec3,
    pub inv_rot: Mat3,
    pub radii: Vec3,
    region: Region,
}

impl DefinitionMuscle {
    /// The group this muscle grows and flexes with.
    #[must_use]
    pub fn group(&self) -> Muscle {
        let is = |s: &str| self.name.starts_with(s);
        match self.name {
            _ if is("pectoralis") => Muscle::Pecs,
            _ if is("deltoid") => Muscle::Delts,
            _ if is("trapezius") => Muscle::Traps,
            _ if is("infraspinatus") => Muscle::RearShoulder,
            _ if is("latissimus") => Muscle::Lats,
            _ if is("erector") => Muscle::LowerBack,
            _ if is("rectus abdominis") => Muscle::Abs,
            _ if is("external oblique") => Muscle::Obliques,
            _ if is("serratus") => Muscle::Serratus,
            _ if is("gluteus") => Muscle::Glutes,
            _ if is("triceps") => Muscle::Triceps,
            "biceps brachii" | "brachialis" => Muscle::Biceps,
            "biceps femoris" | "semitendinosus" => Muscle::Hamstrings,
            "adductors" => Muscle::Adductors,
            _ if is("forearm") || is("brachioradialis") => Muscle::Forearms,
            _ if is("gastrocnemius") || is("soleus") || is("tibialis") => Muscle::Calves,
            _ => Muscle::Quads,
        }
    }

    /// 0 = left, 1 = right.
    #[must_use]
    pub fn side(&self) -> usize {
        usize::from(self.center.x < 0.0)
    }

    /// How much a skin point rides on this muscle: 1 over its belly, 0 past
    /// its edge.
    #[must_use]
    pub fn cover(&self, p: Vec3) -> f32 {
        let q = self.inv_rot * (p - self.center);
        let r = self.radii * 1.45;
        let deep = 1.0 - smoothstep(0.02, 0.05, (q.y - self.radii.y).abs());
        let t = (1.0 - (q.x / r.x).powi(2) - (q.z / r.z).powi(2)).max(0.0);
        t * t * (3.0 - 2.0 * t) * deep
    }

    fn sdf(&self, p: Vec3) -> f32 {
        ellipsoid(self.inv_rot * (p - self.center), self.radii)
    }
}

/// Ray from `o` along `d`: the nearest hit on the mesh.
fn ray_hit(o: Vec3, d: Vec3, pos: &[Vec3], faces: &[[u32; 3]]) -> Option<Vec3> {
    let mut best = f32::MAX;
    for f in faces {
        let (a, b, c) = (pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]);
        let e1 = b - a;
        let e2 = c - a;
        let pv = d.cross(e2);
        let det = e1.dot(pv);
        if det.abs() < 1e-12 {
            continue;
        }
        let inv = 1.0 / det;
        let tv = o - a;
        let u = tv.dot(pv) * inv;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let qv = tv.cross(e1);
        let v = d.dot(qv) * inv;
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = e2.dot(qv) * inv;
        if t > 1e-5 && t < best {
            best = t;
        }
    }
    (best < f32::MAX).then(|| o + d * best)
}

fn frame_rot(x: Vec3, y: Vec3) -> Quat {
    let y = y.normalize_or(Vec3::Y);
    let x = x.reject_from(y).normalize_or(y.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
}

struct Seg {
    a: Vec3,
    b: Vec3,
    region: Region,
}

fn seg_dist(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let u = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
    (a + ab * u - p).length()
}

/// Superficial muscles placed under `body`'s skin.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn definition_muscles(rig: &PersonaRig, joints: &[Vec3], body: &[Vec3], faces: &[[u32; 3]], muscle: f32, female: f32) -> Vec<DefinitionMuscle> {
    let female = female > 0.5;
    let j = |n: &str| joints[rig.joint(n).expect("MHR joint")];
    let (root, sp1, sp2, sp3, neck) = (j("root"), j("c_spine1"), j("c_spine2"), j("c_spine3"), j("c_neck"));
    // Torso scale against the reference body (root to neck 0.507 m).
    let s = (neck.y - root.y) / 0.507;
    let m = muscle.clamp(0.6, 1.6);
    let mut out = Vec::new();
    let mut add = |name: &'static str, region: Region, hit: Option<Vec3>, normal: Vec3, fibre: Vec3, len: f32, width: f32, thick: f32| {
        let Some(h) = hit else { return };
        let thick = thick * s * m.sqrt();
        let rot = frame_rot(fibre, normal);
        // Top of the muscle just under the skin.
        let center = h - normal.normalize() * (thick + 0.0015);
        out.push(DefinitionMuscle {
            name,
            center,
            inv_rot: Mat3::from_quat(rot.inverse()),
            radii: Vec3::new(len * 0.5 * s, thick, width * 0.5 * s * m.powf(0.3)),
            region,
        });
    };
    let cast = |o: Vec3, d: Vec3| ray_hit(o, d.normalize(), body, faces);
    let spine_z = |y: f32| {
        // Spine depth at height y (between the spine joints).
        let pts = [root, sp1, sp2, sp3, neck];
        let mut z = pts[0].z;
        for w in pts.windows(2) {
            if y >= w[0].y && y <= w[1].y {
                let t = (y - w[0].y) / (w[1].y - w[0].y);
                z = w[0].z + (w[1].z - w[0].z) * t;
            }
        }
        if y > neck.y {
            z = neck.z;
        }
        z
    };
    for side in [1.0_f32, -1.0] {
        let pf = if side > 0.0 { "l_" } else { "r_" };
        let sd = side as i8;
        let jj = |n: &str| j(&format!("{pf}{n}"));
        let (sh, el, wr, hip, kn, an) = (jj("uparm"), jj("lowarm"), jj("wrist"), jj("upleg"), jj("lowleg"), jj("talocrural"));
        let xw = sh.x.abs() / 0.162; // shoulder width scale
        let fwd = Vec3::Z;
        let lat = Vec3::X * side;
        // Torso point on the mid-depth plane at (x from the midline, y).
        let tp = |x: f32, y: f32| Vec3::new(x * xw * side, y, spine_z(y) + 0.04 * s);
        let front = |x: f32, y: f32, out_lat: f32| {
            let d = (fwd + lat * out_lat).normalize();
            (cast(tp(x, y), d), d)
        };
        let back = |x: f32, y: f32, out_lat: f32| {
            let d = (-fwd + lat * out_lat).normalize();
            (cast(tp(x, y) - fwd * (0.03 * s), d), d)
        };
        let up = Vec3::Y;
        let t = Region::Torso;
        // --- Front of the torso -------------------------------------------------
        // Pectoralis major: fan from the sternum to the arm; its lower edge
        // makes the line under the chest.
        // (On women the breast covers it.)
        if !female {
            let (h, d) = front(0.072, sp3.y - 0.010 * s, 0.15);
            add("pectoralis major", t, h, d, lat + up * 0.18, 0.165, 0.115, 0.022);
            let (h, d) = front(0.115, sp3.y + 0.030 * s, 0.35);
            add("pectoralis major (clavicular head)", t, h, d, lat + up * 0.35, 0.10, 0.05, 0.014);
        }
        // Rectus abdominis: three segments above the navel and a long lower
        // one, each side of the linea alba. GUESS: on women one long smooth
        // belly per side (the athletic "ab line"), the lower abdomen soft.
        let rows: &[(f32, f32, f32)] = if female {
            &[(0.5 * (sp2.y + sp1.y) + 0.012 * s, 0.20, 0.008)]
        } else {
            &[(sp2.y + 0.036 * s, 0.056, 0.011), (sp2.y - 0.024 * s, 0.054, 0.011), (sp1.y + 0.028 * s, 0.056, 0.011), (sp1.y - 0.060 * s, 0.10, 0.011)]
        };
        for &(y, len, thick) in rows {
            let (h, d) = front(0.034, y, 0.05);
            add("rectus abdominis", t, h, d, up, len, 0.058, thick);
        }
        // External oblique over the flank, ending at the iliac furrow.
        let (h, d) = front(0.112, sp1.y + 0.005 * s, 1.3);
        add("external oblique", t, h, d, up + lat * 0.25, 0.15, 0.075, 0.016);
        // Serratus anterior: fingers on the ribs under the arm.
        for k in 0..3 {
            let (h, d) = front(0.118, sp3.y - (0.075 + 0.032 * k as f32) * s, 2.2);
            add("serratus anterior", t, h, d, lat * 0.6 - up + fwd * 0.4, 0.045, 0.022, 0.008);
        }
        // --- Back --------------------------------------------------------------
        let (h, d) = back(0.05, neck.y - 0.005 * s, 0.25);
        // From the neck down and out to the tip of the shoulder.
        add("trapezius (upper)", t, h, d, lat - up * 0.35, 0.09, 0.05, 0.007);
        let (h, d) = back(0.055, sp3.y - 0.03 * s, 0.05);
        add("trapezius (middle)", t, h, d, lat * 0.4 + up, 0.13, 0.08, 0.010);
        let (h, d) = back(0.095, sp3.y - 0.045 * s, 0.5);
        add("infraspinatus and teres", t, h, d, lat + up * 0.2, 0.09, 0.06, 0.013);
        let (h, d) = back(0.105, sp2.y - 0.005 * s, 0.7);
        add("latissimus dorsi", t, h, d, up + lat * 0.35, 0.20, 0.09, 0.016);
        let (h, d) = back(0.030, sp1.y + 0.03 * s, 0.0);
        add("erector spinae", t, h, d, up, 0.26, 0.042, 0.016);
        let (h, d) = back(0.085, root.y - 0.07 * s, 0.25);
        add("gluteus maximus", t, h, d, lat - up * 0.6, 0.17, 0.13, 0.03);
        let (h, d) = front(0.115, root.y - 0.005 * s, 2.5);
        add("gluteus medius", t, h, d, up - lat * 0.3, 0.09, 0.07, 0.016);

        // --- Limbs ----------------------------------------------------------------
        // Point on a limb axis a..b at fraction u, cast out at `ang` degrees
        // around it from the front (positive toward the outside).
        let limb = |a: Vec3, b: Vec3, u: f32, ang: f32| {
            let ax = (b - a).normalize();
            let f0 = fwd.reject_from(ax).normalize();
            // Outside, perpendicular to the axis and the front.
            let l0 = lat.reject_from(ax).reject_from(f0).normalize_or(lat);
            let (sa, ca) = ang.to_radians().sin_cos();
            let d = f0 * ca + l0 * sa;
            (cast(a.lerp(b, u), d), d, ax)
        };
        let ua = Region::UpArm(sd);
        let la = Region::LowArm(sd);
        let th = Region::Thigh(sd);
        let sn = Region::Shin(sd);
        // Deltoid: cap over the shoulder (front, side and back heads).
        for (ang, name) in [(25.0, "deltoid (front)"), (90.0, "deltoid (side)"), (150.0, "deltoid (back)")] {
            let (h, d, ax) = limb(sh, el, 0.13, ang);
            add(name, ua, h, d, ax, 0.12, 0.06, 0.014);
        }
        let (h, d, ax) = limb(sh, el, 0.55, -10.0);
        add("biceps brachii", ua, h, d, ax, 0.14, 0.05, 0.016);
        let (h, d, ax) = limb(sh, el, 0.45, 140.0);
        add("triceps (lateral head)", ua, h, d, ax, 0.11, 0.04, 0.013);
        let (h, d, ax) = limb(sh, el, 0.50, -150.0);
        add("triceps (long head)", ua, h, d, ax, 0.14, 0.045, 0.014);
        let (h, d, ax) = limb(sh, el, 0.62, 80.0);
        add("brachialis", ua, h, d, ax, 0.08, 0.03, 0.008);
        let (h, d, ax) = limb(el, wr, 0.22, 40.0);
        add("brachioradialis", la, h, d, ax, 0.17, 0.035, 0.012);
        let (h, d, ax) = limb(el, wr, 0.25, 120.0);
        add("forearm extensors", la, h, d, ax, 0.18, 0.04, 0.010);
        let (h, d, ax) = limb(el, wr, 0.25, -60.0);
        add("forearm flexors", la, h, d, ax, 0.18, 0.05, 0.011);
        // Thigh.
        let (h, d, ax) = limb(hip, kn, 0.45, 5.0);
        add("rectus femoris", th, h, d, ax, 0.24, 0.06, 0.016);
        let (h, d, ax) = limb(hip, kn, 0.55, 70.0);
        add("vastus lateralis", th, h, d, ax, 0.26, 0.08, 0.016);
        let (h, d, ax) = limb(hip, kn, 0.80, -40.0);
        add("vastus medialis", th, h, d, ax, 0.11, 0.06, 0.018);
        let (h, d, ax) = limb(hip, kn, 0.28, -85.0);
        add("adductors", th, h, d, ax, 0.18, 0.08, 0.016);
        let (h, d, ax) = limb(hip, kn, 0.32, 20.0);
        add("sartorius and tensor (upper)", th, h, d, ax, 0.08, 0.03, 0.006);
        let (h, d, ax) = limb(hip, kn, 0.50, 155.0);
        add("biceps femoris", th, h, d, ax, 0.22, 0.05, 0.014);
        let (h, d, ax) = limb(hip, kn, 0.50, -155.0);
        add("semitendinosus", th, h, d, ax, 0.22, 0.05, 0.014);
        // Calf and shin.
        let (h, d, ax) = limb(kn, an, 0.27, -150.0);
        add("gastrocnemius (medial head)", sn, h, d, ax, 0.15, 0.05, 0.016);
        let (h, d, ax) = limb(kn, an, 0.25, 150.0);
        add("gastrocnemius (lateral head)", sn, h, d, ax, 0.13, 0.042, 0.014);
        let (h, d, ax) = limb(kn, an, 0.52, 110.0);
        add("soleus", sn, h, d, ax, 0.16, 0.05, 0.010);
        let (h, d, ax) = limb(kn, an, 0.32, 35.0);
        add("tibialis anterior", sn, h, d, ax, 0.20, 0.03, 0.010);
    }
    out
}

/// How far each skin vertex rides on each muscle group (left, right):
/// `(group * 2 + side, share)` pairs, shares above 1 % only.
#[must_use]
pub fn muscle_cover(body: &[Vec3], muscles: &[DefinitionMuscle]) -> Vec<Vec<(u8, f32)>> {
    body.iter()
        .map(|&p| {
            let mut on: Vec<(u8, f32)> = Vec::new();
            for m in muscles {
                let w = m.cover(p);
                if w > 0.01 {
                    let id = (m.group() as usize * 2 + m.side()) as u8;
                    match on.iter_mut().find(|o| o.0 == id) {
                        // The heads of one muscle share the skin between them.
                        Some(o) => o.1 = o.1.max(w),
                        None => on.push((id, w)),
                    }
                }
            }
            on
        })
        .collect()
}

/// How much forearm muscle there still is at `p`: all of it below the elbow,
/// none in the last third, where only tendons run on to the wrist. Without
/// this the muscles end in a step above the wrist. 1 away from the forearms.
fn forearm_belly(p: Vec3, arms: &[[Vec3; 2]; 2]) -> f32 {
    arms.iter()
        .map(|&[elbow, wrist]| {
            let bone = wrist - elbow;
            let t = (p - elbow).dot(bone) / bone.length_squared();
            let near = (p - elbow - bone * t).length() < 0.12;
            // GUESS: ends by eye, from where the bellies turn to tendon.
            if near && t < 1.4 { 1.0 - smoothstep(0.22, 0.66, t) } else { 1.0 }
        })
        .fold(1.0, f32::min)
}

/// The same for the lower leg: the relief is softer there, and gone where
/// the calf runs into the heel tendon, or it ends in a step above the ankle.
fn calf_belly(p: Vec3, legs: &[[Vec3; 2]; 2]) -> f32 {
    legs.iter()
        .map(|&[knee, ankle]| {
            let bone = ankle - knee;
            let t = (p - knee).dot(bone) / bone.length_squared();
            let near = (p - knee - bone * t).length() < 0.15;
            // GUESS: strength and ends by eye.
            if near && (0.0..1.4).contains(&t) {
                (1.0 - 0.45 * smoothstep(0.0, 0.15, t)) * (1.0 - smoothstep(0.3, 0.62, t))
            } else {
                1.0
            }
        })
        .fold(1.0, f32::min)
}

/// Grows (or wastes) single muscles under the skin.
fn grow_muscles(
    body: &mut [Vec3],
    faces: &[[u32; 3]],
    muscles: &[DefinitionMuscle],
    sizes: &[[f32; 2]; MUSCLES],
    forearms: &[[Vec3; 2]; 2],
) {
    let raw: Vec<f32> = body
        .iter()
        .map(|&p| {
            // The heads of one muscle share the skin between them.
            let mut on = [[0.0_f32; 2]; MUSCLES];
            for m in muscles {
                let (g, side) = (m.group(), m.side());
                if sizes[g as usize][side] != 0.0 {
                    // GUESS: one step adds a little under half the visible
                    // thickness; broad sheets hide more under the skin.
                    let step = m.radii.y
                        * match g {
                            Muscle::Lats => 1.3,
                            Muscle::Abs => 0.9,
                            Muscle::Traps => 0.65,
                            // Mostly the big one behind, not the hip side.
                            Muscle::Glutes if m.name == "gluteus medius" => 0.12,
                            _ => 0.45,
                        };
                    let o = &mut on[g as usize][side];
                    *o = o.max(step * m.cover(p));
                }
            }
            on[Muscle::Forearms as usize].iter_mut().for_each(|w| *w *= forearm_belly(p, forearms));
            on.iter().flatten().zip(sizes.iter().flatten()).map(|(a, b)| a * b).sum()
        })
        .collect();
    let grow = smooth(&raw, &adjacency(body.len(), faces), 6);
    let normals = vertex_normals(body, faces);
    for ((p, n), g) in body.iter_mut().zip(&normals).zip(&grow) {
        *p += *n * *g;
    }
}

/// Sculpts muscle definition into `body` (in place) and returns the relief
/// per vertex (metres, along the normal).
///
/// # Panics
/// Panics if the rig lacks MHR's body joints.
#[must_use]
pub fn sculpt_definition(body: &mut [Vec3], faces: &[[u32; 3]], rig: &PersonaRig, joints: &[Vec3], params: DefinitionParams) -> Vec<f32> {
    let j = |n: &str| joints[rig.joint(n).expect("MHR joint")];
    let forearms = [[j("l_lowarm"), j("l_wrist")], [j("r_lowarm"), j("r_wrist")]];
    let shins = [[j("l_lowleg"), j("l_talocrural")], [j("r_lowleg"), j("r_talocrural")]];
    let mut muscles = definition_muscles(rig, joints, body, faces, params.muscle, params.female);
    if params.sizes != [[0.0; 2]; MUSCLES] {
        grow_muscles(body, faces, &muscles, &params.sizes, &forearms);
        muscles = definition_muscles(rig, joints, body, faces, params.muscle, params.female);
        for m in &mut muscles {
            m.radii.y *= (1.0 + 0.22 * params.sizes[m.group() as usize][m.side()]).max(0.4);
        }
    }
    // Nearest-bone regions.
    let mut segs = vec![
        Seg { a: j("root"), b: j("c_spine1"), region: Region::Torso },
        Seg { a: j("c_spine1"), b: j("c_spine3"), region: Region::Torso },
        Seg { a: j("c_spine3"), b: j("c_neck"), region: Region::Torso },
        Seg { a: j("c_neck"), b: j("c_head"), region: Region::Neck },
        Seg { a: j("c_head"), b: j("c_head_null"), region: Region::Head },
    ];
    for (pf, sd) in [("l_", 1i8), ("r_", -1i8)] {
        let jj = |n: &str| j(&format!("{pf}{n}"));
        segs.push(Seg { a: jj("clavicle"), b: jj("uparm"), region: Region::Torso });
        segs.push(Seg { a: j("root"), b: jj("upleg"), region: Region::Torso });
        segs.push(Seg { a: jj("uparm"), b: jj("lowarm"), region: Region::UpArm(sd) });
        segs.push(Seg { a: jj("lowarm"), b: jj("wrist"), region: Region::LowArm(sd) });
        segs.push(Seg { a: jj("wrist"), b: jj("middle1"), region: Region::Hand(sd) });
        segs.push(Seg { a: jj("upleg"), b: jj("lowleg"), region: Region::Thigh(sd) });
        segs.push(Seg { a: jj("lowleg"), b: jj("talocrural"), region: Region::Shin(sd) });
        segs.push(Seg { a: jj("talocrural"), b: jj("ball"), region: Region::Foot(sd) });
    }
    let n = body.len();
    let normals = vertex_normals(body, faces);
    let vis = params.visibility() * params.amount;
    // Fat over the muscles (GUESS: ~2 mm at 8 % fat, ~9 mm at 30 %).
    let cover = 0.0015 + params.body_fat.clamp(0.04, 0.5) * 0.025;
    let mut raw = vec![0.0_f32; n];
    let threads = std::thread::available_parallelism().map_or(4, |c| c.get());
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (ci, part) in raw.chunks_mut(chunk).enumerate() {
            let (body, normals, segs, muscles) = (&*body, &normals, &segs, &muscles);
            sc.spawn(move || {
                for (o, r) in part.iter_mut().enumerate() {
                    let i = ci * chunk + o;
                    let p = body[i];
                    let region = segs
                        .iter()
                        .map(|s| (seg_dist(p, s.a, s.b), s.region))
                        .fold((f32::MAX, Region::Torso), |a, b| if b.0 < a.0 { b } else { a })
                        .1;
                    let mut u = f32::MAX;
                    for mu in muscles {
                        if mu.region != region {
                            continue;
                        }
                        if (p - mu.center).length() - mu.radii.max_element() > 0.03 {
                            continue;
                        }
                        // GUESS: 7 mm blend gives grooves about as wide as a
                        // lean athlete's.
                        u = smin(u.min(1.0), mu.sdf(p), 0.007);
                    }
                    if u > 0.5 {
                        continue;
                    }
                    let _ = normals;
                    // Where the skin would sit over the muscles.
                    let want = cover - u;
                    let w = 1.0 - smoothstep(cover + 0.006, cover + 0.022, u);
                    *r = want.clamp(-0.012, 0.010) * w;
                }
            });
        }
    });
    // Keep only the relief: subtract a wide smoothing of it.
    let adj = adjacency(n, faces);
    let low = smooth(&raw, &adj, 60);
    let mut relief: Vec<f32> = raw.iter().zip(&low).map(|(a, b)| (a - b) * vis).collect();
    relief = smooth(&relief, &adj, 2);
    // Trunk and arm muscles meet over the shoulder blade's tip, where bone
    // lies right under the skin: no relief there, or it stands up as a knob.
    for tip in ["l_uparm", "r_uparm"].map(&j) {
        for (r, p) in relief.iter_mut().zip(body.iter()) {
            let d = *p - tip;
            if d.y > -0.05 && d.z < 0.02 {
                *r *= smoothstep(0.05, 0.13, d.length());
            }
        }
    }
    for (r, p) in relief.iter_mut().zip(body.iter()) {
        *r *= forearm_belly(*p, &forearms) * calf_belly(*p, &shins);
    }
    for (i, p) in body.iter_mut().enumerate() {
        let r = relief[i].clamp(-0.006, 0.005);
        relief[i] = r;
        *p += normals[i] * r;
    }
    relief
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn vertex_normals(v: &[Vec3], faces: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; v.len()];
    for f in faces {
        let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
        let fnrm = (b - a).cross(c - a);
        for &i in f {
            n[i as usize] += fnrm;
        }
    }
    n.into_iter().map(|x| x.normalize_or(Vec3::Y)).collect()
}

fn adjacency(n: usize, faces: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for f in faces {
        for k in 0..3 {
            let (a, b) = (f[k] as usize, f[(k + 1) % 3]);
            if !adj[a].contains(&b) {
                adj[a].push(b);
                adj[b as usize].push(a as u32);
            }
        }
    }
    adj
}

fn smooth(x: &[f32], adj: &[Vec<u32>], iterations: usize) -> Vec<f32> {
    let mut a = x.to_vec();
    for _ in 0..iterations {
        a = (0..a.len())
            .map(|i| {
                if adj[i].is_empty() {
                    return a[i];
                }
                let avg = adj[i].iter().map(|&u| a[u as usize]).sum::<f32>() / adj[i].len() as f32;
                a[i] * 0.4 + avg * 0.6
            })
            .collect();
    }
    a
}
