//! Axial bones of the Masai cow, fitted to the existing photo-registered rig.
//! Danowitz & Solounias (2015), table 1 and fig. 5 (AMNH 82001), supply the
//! cervical profile. Van Sittert (2015), tables 2.2 and 2.5, supplies vertebral
//! counts and axial spacing. Rib bow and scapular proportions were measured on
//! MNHNL 132557, an adult Northern bull. Mounting angles, articular contours,
//! disc gaps, and the transfer to this smaller Masai cow are estimates.

use super::{
    Bones,
    bone_profile::{self, Section},
};
use crate::flesh::Body;
use crate::plan::{Bone, Flesh, Plan, bone::*};
use bevy_math::{Vec2, Vec3, vec3};

#[path = "giraffe_rib_sections.rs"]
mod giraffe_rib_sections;

// C1–C7: AMNH 82001 centrum length and minimum lamina breadth (mm).
const NECK_SERIES: [[f32; 2]; 7] = [
    [150.56, 101.06],
    [297.99, 31.86],
    [310.0, 34.11],
    [297.0, 38.32],
    [293.0, 43.33],
    [284.0, 49.30],
    [271.79, 68.26],
];

// C2–C7 regression at the modeled 729 kg (m). Values are half the
// dorsoventral centrum diameter and full spinous height. Van Sittert,
// appendix 1. The capsule follows the measured axis, with fitted facets.
const NECK_CENTRA: [[f32; 2]; 6] = [
    [0.0287, 0.0408],
    [0.0327, 0.0421],
    [0.0361, 0.0426],
    [0.0401, 0.0446],
    [0.0430, 0.0479],
    [0.0417, 0.0660],
];

// T1–T14 and L1–L5 postnatal body-length regressions (mm and kg).
const TRUNK_SERIES: [[f32; 2]; 19] = [
    [4.74, 0.436],
    [7.58, 0.356],
    [6.99, 0.336],
    [6.31, 0.338],
    [8.58, 0.279],
    [6.59, 0.307],
    [6.51, 0.303],
    [5.60, 0.323],
    [6.52, 0.300],
    [7.32, 0.281],
    [7.25, 0.283],
    [7.11, 0.286],
    [6.68, 0.298],
    [7.36, 0.289],
    [6.74, 0.308],
    [7.00, 0.307],
    [7.79, 0.295],
    [7.49, 0.304],
    [6.78, 0.318],
];
const THORACIC: usize = 14;
const STERNAL: usize = 8;

// Measured left rib chords relative to rib VIII in the museum scan.
const RIB_CHORDS: [f32; THORACIC] = [
    0.653, 0.722, 0.810, 0.873, 0.922, 0.950, 0.987, 1.000, 0.989, 0.943, 0.868, 0.773, 0.731,
    0.655,
];

struct Rib {
    joint: usize,
    across: Vec3,
    sections: [Section; 21],
}

pub(super) struct Axial {
    bones: Vec<Vec<Flesh>>,
    ribs: Vec<Rib>,
}

// Arc-length sampling keeps dimensions proportional to the measured centra
// even where the fitted rail changes heading at the base of the neck.
fn rail(curve: impl Fn(f32) -> Vec3) -> impl Fn(f32) -> Vec3 {
    let points: [Vec3; 65] = std::array::from_fn(|i| curve(i as f32 / 64.0));
    let mut distances = [0.0_f32; 65];
    for i in 1..distances.len() {
        distances[i] = distances[i - 1] + points[i - 1].distance(points[i]);
    }
    move |u| {
        let distance = u.clamp(0.0, 1.0) * distances[64];
        let end = distances.partition_point(|&x| x < distance).clamp(1, 64);
        let start = end - 1;
        let t = (distance - distances[start]) / (distances[end] - distances[start]);
        points[start].lerp(points[end], t)
    }
}

fn arch(b: &mut Bones, id: usize, a: Vec3, z: Vec3, r: f32, width: f32, crest: f32) {
    let along = (z - a).normalize();
    let up = along.cross(Vec3::X).normalize();
    let mid = a.lerp(z, 0.5);
    b.put(id, a, mid, r, r * 0.82, 1.06);
    b.put(id, mid, z, r * 0.82, r * 0.95, 1.06);
    let tip = b.under(mid, up, 0.026 * b.plan.skin.size);
    let high = crest.min(mid.distance(tip));
    let root = mid + up * (r * 0.76);
    let ridge = mid + up * high + along * (z.distance(a) * 0.10);
    b.put(
        id,
        root - along * (0.22 * z.distance(a)),
        ridge,
        r * 0.48,
        r * 0.25,
        0.69,
    );
    b.put(
        id,
        root + along * (0.16 * z.distance(a)),
        ridge,
        r * 0.43,
        r * 0.24,
        0.67,
    );
    for side in [-1.0, 1.0] {
        let out = Vec3::X * side * width;
        b.put(id, root, mid + out, r * 0.60, r * 0.37, 0.90);
        for end in [a, z] {
            let facet = end.lerp(mid, 0.15) + out * 0.70 + up * (r * 0.62);
            b.put(id, end.lerp(mid, 0.25), facet, r * 0.56, r * 0.49, 0.86);
        }
    }
}

fn neck(b: &mut Bones) -> Vec<Vec<Flesh>> {
    let base = b.plan.bones[NECK].head;
    let mid = b.plan.bones[NAPE].head;
    let poll = b.plan.bones[NAPE].tail;
    // Interpolate the existing cervical hinge. C4 and C3 sit on opposite
    // sides of it and retain the existing two-joint neck animation.
    let split = base.distance(mid) / (base.distance(mid) + mid.distance(poll));
    let control =
        (mid - base * (1.0 - split).powi(2) - poll * split.powi(2)) / (2.0 * split * (1.0 - split));
    let curve = |t: f32| base.lerp(control, t).lerp(control.lerp(poll, t), t);
    let lower = rail(|t| curve(t * split));
    let upper = rail(|t| curve(split + (1.0 - split) * t));
    let length = base.distance(mid) + mid.distance(poll);
    let upper_total = NECK_SERIES[..3].iter().map(|v| v[0]).sum::<f32>();
    let lower_total = NECK_SERIES[3..].iter().map(|v| v[0]).sum::<f32>();
    let fit = length / (upper_total + lower_total);
    let mut pieces = Vec::new();
    let mut t = 0.0;
    for (i, [length, breadth]) in NECK_SERIES.into_iter().enumerate().rev() {
        if i == 2 {
            t = 0.0;
        }
        let (id, step, a, z) = if i >= 3 {
            let step = length / lower_total;
            (NECK, step, lower(t + 0.045 * step), lower(t + 0.955 * step))
        } else {
            let step = length / upper_total;
            (NAPE, step, upper(t + 0.045 * step), upper(t + 0.955 * step))
        };
        if i == 0 {
            // Atlas: paired lateral masses and a patent vertebral canal.
            let center = a.lerp(z, 0.5);
            let up = (z - a).normalize().cross(Vec3::X);
            let side = Vec3::X * (breadth * fit * 0.55);
            let high = up * (breadth * fit * 0.37);
            let looped = [
                center + side,
                center + high,
                center - side,
                center - high,
                center + side,
            ];
            b.chain(id, &looped, 11.5 * fit, 11.5 * fit);
            for s in [-1.0, 1.0] {
                b.put(id, a + side * s, z + side * s, 15.0 * fit, 15.0 * fit, 0.87);
                b.put(
                    id,
                    center + side * s,
                    center + side * (1.42 * s),
                    14.0 * fit,
                    9.0 * fit,
                    0.80,
                );
            }
        } else {
            let [r, crest] = NECK_CENTRA[i - 1].map(|v| v * b.plan.skin.size / 0.90);
            arch(
                b,
                id,
                a,
                z,
                r,
                (r * 1.25).max(breadth * fit * 0.60),
                crest + r,
            );
        }
        pieces.push(std::mem::take(&mut b.all));
        t += step;
    }
    pieces
}

fn ribs(b: &Bones, top: Vec3, joint: usize, i: usize, trunk: &[Flesh]) -> [Rib; 2] {
    let scale = b.plan.skin.size;
    let floor = b.within(trunk, top, Vec3::NEG_Y, 0.055 * scale);
    let length = (0.667 * scale * RIB_CHORDS[i]).min(top.distance(floor) * 0.94);
    [-1.0, 1.0].map(|side| {
        let start = top + vec3(side * 0.046, -0.006, 0.012) * scale;
        let lateral = if i < STERNAL { 0.045 } else { 0.090 };
        let sweep = (0.035 + 0.009 * i as f32) * scale;
        let end = start + vec3(side * lateral * scale, -length, -sweep);
        let axis = (end - start).normalize();
        let across = vec3(0.93 * side, 0.0, -0.37)
            .reject_from_normalized(axis)
            .normalize();
        let depth = axis.cross(across) * side;
        let chord = start.distance(end);
        let sections = std::array::from_fn(|k| {
            let center = start.lerp(end, k as f32 / 20.0);
            if k == 0 || k == 20 {
                return Section {
                    center,
                    radii: Vec2::ZERO,
                };
            }
            let [bow, side, width, height] = giraffe_rib_sections::SECTIONS[i][k - 1];
            Section {
                center: center + chord * (across * bow + depth * side),
                radii: Vec2::new(width, height) * chord,
            }
        });
        Rib {
            joint,
            across,
            sections,
        }
    })
}

pub(super) fn axial(b: &mut Bones) -> Axial {
    let mut parts = neck(b);
    let mut rib_cage = Vec::with_capacity(2 * THORACIC);
    let scale = b.plan.skin.size;
    // The thorax and loin are registered to the current rig with T1 at the
    // neck base. The lower boundary is just cranial to the fixed sacrum.
    let first = b.plan.bones[NECK].head - vec3(0.0, 0.025, 0.041) * scale;
    let middle = b.plan.bones[LOIN].head;
    let last = b.plan.bones[PELVIS]
        .head
        .lerp(b.plan.bones[TAIL].head, 0.68)
        + Vec3::Y * (0.05 * scale);
    let curve = rail(|t| first.lerp(middle, t).lerp(middle.lerp(last, t), t));
    let lengths = TRUNK_SERIES.map(|[a, exponent]| a * b.plan.mass.powf(exponent));
    let total = lengths.iter().sum::<f32>();
    let trunk: Vec<Flesh> = [CHEST, LOIN, PELVIS].map(|id| b.plan.on(id)).concat();
    let (mut t, mut breast) = (0.0, Vec::new());
    for (i, length) in lengths.into_iter().enumerate() {
        let step = length / total;
        let a = curve(t + 0.14 * step);
        let z = curve(t + 0.86 * step);
        let center = a.lerp(z, 0.5);
        let id = if center.z > b.plan.bones[CHEST].head.z {
            CHEST
        } else if center.z > b.plan.bones[LOIN].head.z {
            LOIN
        } else {
            PELVIS
        };
        // arch() expects its axis to run cranially.
        let r = if i == 0 { 0.039 } else { 0.027 } * scale;
        let width = if i >= THORACIC { 0.075 } else { 0.047 } * scale;
        // From the foramen roof to the tip, at the modeled 729 kg.
        // Van Sittert (2015), appendix 1, pp. 138–139.
        let crest = [
            0.157, 0.217, 0.249, 0.252, 0.246, 0.235, 0.218, 0.196, 0.168, 0.146, 0.125, 0.106,
            0.091, 0.082, 0.076, 0.072, 0.073, 0.070, 0.065,
        ][i] * (scale / 0.90)
            + r;
        arch(b, id, z, a, r, width, crest);
        parts.push(std::mem::take(&mut b.all));
        if i < THORACIC {
            let top = center;
            rib_cage.extend(ribs(b, top, id, i, &trunk));
            if i < STERNAL {
                let floor = b.within(&trunk, top, Vec3::NEG_Y, 0.108 * scale);
                breast.push(floor - Vec3::Z * ((0.035 + 0.009 * i as f32) * scale));
            }
        }
        t += step;
    }
    b.chain(CHEST, &breast, 0.022 * scale, 0.016 * scale);
    parts.push(std::mem::take(&mut b.all));

    let sacrum = last.lerp(b.plan.bones[TAIL].head, 0.72);
    b.put(PELVIS, last, sacrum, 0.043 * scale, 0.035 * scale, 1.6);
    parts.push(std::mem::take(&mut b.all));
    Axial {
        bones: parts,
        ribs: rib_cage,
    }
}

pub(super) fn ossicones(b: &mut Bones) {
    let skull = crate::giraffe::skull();
    let scale = b.plan.skin.size;
    // Shaft thickness and taper from FMNH 127880, Kargopoulos et al.
    // (2024), figure 7G and cranial landmark curve 2. The symmetric path is
    // registered to the cow's existing photographed ossicone silhouette.
    let root = [48.0, -449.0, 162.0];
    let low = [58.0, -468.0, 219.0];
    let high = [70.0, -490.0, 269.0];
    let tip = [76.0, -506.0, 304.0];
    for side in [-1.0, 1.0] {
        let at = |[x, y, z]: [f32; 3]| Vec3::from_array(skull.at([side * x, y, z])) * scale;
        b.put(HEAD, at(root), at(low), 0.025 * scale, 0.022 * scale, 0.92);
        b.put(HEAD, at(low), at(high), 0.022 * scale, 0.015 * scale, 0.94);
        b.put(HEAD, at(high), at(tip), 0.015 * scale, 0.010 * scale, 0.96);
    }
}

#[path = "giraffe_bone_fields.rs"]
mod limb_fields;

pub(super) fn limbs(body: &mut Body, plan: &Plan) {
    use bone_profile::{Mount, Surface};
    use limb_fields::*;
    use std::sync::OnceLock;

    // Both sides, different seeds, and the same shape across poses share the
    // normalized field extraction. Their landmark mounts stay independent.
    static SURFACES: OnceLock<[Surface; 7]> = OnceLock::new();
    let [
        scapula,
        humerus,
        radius,
        metacarpus,
        femur,
        tibia,
        metatarsus,
    ] = SURFACES.get_or_init(|| {
        [
            SCAPULA,
            HUMERUS,
            RADIUS_ULNA,
            METACARPE,
            FEMUR,
            TIBIA,
            METATARSE,
        ]
        .map(|field| field.surface())
    });

    for leg in plan.legs {
        let [upper, lower, shaft] = [leg.upper, leg.lower, leg.cannon];
        let Bone {
            head: shoulder,
            tail: elbow,
            ..
        } = plan.bones[upper];
        let Bone { tail: wrist, .. } = plan.bones[lower];
        let Bone { tail: fetlock, .. } = plan.bones[shaft];
        let mirrored = shoulder.x < 0.0;
        let up = |a: Vec3, z: Vec3| (z - a).normalize();
        let mut draw = |joint, first, last, profile: &Surface, roll: f32, breadth| {
            let axis = up(first, last);
            let c = vec3(0.0, -axis.z, axis.y).normalize();
            let (s, k) = (roll.to_radians() * shoulder.x.signum()).sin_cos();
            let cranial = c * k + axis.cross(c) * s;
            let mount = Mount {
                joint,
                first,
                last,
                cranial,
                breadth,
                mirrored,
            };
            profile.attach(body, mount, plan.hip, plan.seed);
        };
        if let Some(blade) = leg.blade {
            let dorsal = plan.bones[blade].head;
            // The glenoid floor sits past the humeral head's rotation center
            // along the registered scapular axis. 0.146 of the upper-arm
            // span follows the neutral clearance study of the paired scans.
            let socket = shoulder + up(shoulder, dorsal) * (0.146 * shoulder.distance(elbow));
            draw(blade, socket, dorsal, scapula, 0.0, Vec2::ONE);
        }
        // Fit the wider bull epiphyses to the cow's shoulder and stifle.
        // The following two rolls and breadths are scan-to-rig estimates
        // checked against the existing soft-tissue envelope. Joint centers
        // and span lengths remain fixed.
        let breadth = Vec2::new(0.90, 0.775);
        let scale = plan.skin.size / 0.9;
        let lower_axis = up(wrist, elbow);
        let shaft_axis = up(fetlock, wrist);
        // The end of a dry bone is not the rig's rotation center. Preserve
        // the articular interval and leave room for the carpal and tarsal
        // series. These insets were fitted against the existing gait.
        let distal = wrist + lower_axis * (0.015 * scale);
        if leg.front {
            let radial_head = elbow - lower_axis * (0.055 * scale);
            let metacarpal_base = wrist - shaft_axis * (0.035 * scale);
            draw(upper, elbow, shoulder, humerus, -25.0, breadth);
            draw(lower, distal, radial_head, radius, 20.0, Vec2::ONE);
            draw(shaft, fetlock, metacarpal_base, metacarpus, 0.0, Vec2::ONE);
        } else {
            let tibial_plateau = elbow - lower_axis * (0.065 * scale);
            let metatarsal_base = wrist - shaft_axis * (0.036 * scale);
            draw(upper, elbow, shoulder, femur, 0.0, Vec2::ONE);
            draw(lower, distal, tibial_plateau, tibia, 25.0, breadth);
            draw(shaft, fetlock, metatarsal_base, metatarsus, 0.0, Vec2::ONE);
        }
    }
}

impl Axial {
    pub(super) fn join(self, body: &mut Body, plan: &Plan, cell: f32) {
        for part in self.bones {
            let patch = super::cast(&part, cell, plan.hip, plan.seed, Vec::new());
            let first = body.vertices.len() as u32;
            body.vertices.extend(patch.vertices);
            body.indices
                .extend(patch.indices.into_iter().map(|id| first + id));
        }
        for rib in self.ribs {
            bone_profile::loft(
                body,
                &rib.sections,
                rib.across,
                rib.joint,
                plan.hip,
                plan.seed,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Intent, Walker};

    #[test]
    fn the_axial_cast_has_seven_neck_bones_and_fourteen_rib_pairs() {
        let plan = Plan::giraffe(3);
        let mut recipe = Bones {
            plan: &plan,
            head: Vec::new(),
            all: Vec::new(),
        };
        let axial = axial(&mut recipe);
        assert_eq!(axial.bones.len(), 7 + 14 + 5 + 2);
        assert_eq!(axial.ribs.len(), 28);
        for part in &axial.bones {
            assert!(!part.is_empty());
            assert!(part.iter().all(|f| f.bone == part[0].bone));
        }
        let bare = plan.skeleton(0.013);
        assert!(!bare.indices.is_empty());
        let mut walker = Walker::new(&plan, Vec3::ZERO, 0.0);
        for _ in 0..120 {
            walker.step(1.0 / 120.0, &Intent::go(1.25), |_| 0.0);
        }
        let posed = bare.posed(&walker.pose());
        assert!(posed.iter().all(|(p, n, _)| p.is_finite() && n.is_finite()));
        // Each independently fitted bone follows exactly one rig joint.
        let mut rigid = Body::default();
        axial.join(&mut rigid, &plan, 0.013);
        limbs(&mut rigid, &plan);
        assert!(
            bare.indices[bare.indices.len() - rigid.indices.len()..]
                .chunks_exact(3)
                .all(|tri| {
                    let [a, b, c] =
                        [tri[0], tri[1], tri[2]].map(|i| bare.vertices[i as usize].bones[0]);
                    a == b && a == c
                })
        );
    }
    #[test]
    fn the_mirrored_limb_profiles_remain_closed_and_rigid() {
        let plan = Plan::giraffe(3);
        let mut body = Body {
            rest: plan.bones.iter().map(|b| b.head).collect(),
            ..Default::default()
        };
        limbs(&mut body, &plan);
        let ids = body
            .vertices
            .iter()
            .map(|v| v.bones[0])
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(ids.len(), 14);
        let mut volume = 0.0;
        let mut edges = std::collections::BTreeMap::new();
        for tri in body.indices.chunks_exact(3) {
            let points = [tri[0], tri[1], tri[2]].map(|i| &body.vertices[i as usize]);
            let p = points[0].pos;
            let q = points[1].pos;
            let r = points[2].pos;
            assert!((q - p).cross(r - p).length_squared() > 0.0);
            assert_eq!(points[0].bones, points[1].bones);
            assert_eq!(points[0].bones, points[2].bones);
            assert!(points.iter().all(|v| v.normal.is_finite()));
            volume += p.dot(q.cross(r)) / 6.0;
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0_i32) += if a < b { 1 } else { -1 };
            }
        }
        assert!(volume > 0.0);
        assert!(edges.values().all(|&n| n == 0));
    }
}
