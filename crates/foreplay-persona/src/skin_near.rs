// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A person's skin for any game shader: the colour of every corner of their
//! mesh, where that corner lies at rest, and [`SKIN_NEAR_WGSL`], which draws
//! pores, furrows and lip lines from that place.

use crate::face_detail::{RegionSample, SkinLook, skin_albedo};
use crate::face_space::FaceParams;
use crate::people_bridge::{face_rig, hair_shadow_of};
use bevy_math::Vec3;
use foreplay_people::basis::Basis;
use foreplay_people::{PersonMesh, Person, Region};

/// `human_touch`, `human_seen` and `human_bent`.
pub const SKIN_NEAR_WGSL: &str = include_str!("../shaders/skin_near.wgsl");

/// Where a corner lies on the body at rest, and on which part of the face.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinPlace {
    /// Centimetres.
    pub at: [f32; 3],
    /// Lips, nose, cheeks, lids. On the fingers, where `face` is 0, the second goes from 0 at the
    /// knuckle through 1 and 2 at the joints to 2.9 at the tip (a thumb has one joint and ends at 1.7), the third from 0 at the last joint to
    /// 1 at the tip, and the fourth round it from 0 over the nail to 1 below.
    pub zones: [f32; 4],
    /// 1 on the front of the face, 0 on the body.
    pub face: f32,
}

/// Linear colour and place of every corner of `mesh`, which is `person` at rest: lips, lids, cheeks and
/// moles; skin shows under the hair, tinted by the roots.
#[must_use]
pub fn skin_near(person: &Person, looks: &FaceParams, mesh: &PersonMesh) -> Option<(Vec<[f32; 3]>, Vec<SkinPlace>)> {
    let f = &face_rig().ok()?.regions;
    let tone = SkinLook { age_years: looks.age_years, sex_spectrum: looks.sex_spectrum, melanin: looks.melanin, seed: looks.seed, lip_colour: looks.lip_colour, bare: looks.bare, eye_shade: looks.eye_shade, uneven: looks.uneven, aged: looks.aging.as_ref().map_or_else(Default::default, |a| a.for_face(looks).skin()), ..SkinLook::default() };
    let base = &Basis::builtin().base;
    let plain = person.skin_albedo();
    // As light as the recipe asks: measured on the plain skin of the body.
    let light = |c: [f32; 3]| 0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2];
    let k = light(plain) / light(skin_albedo(Vec3::new(0.0, 120.0, 10.0), &RegionSample::default(), &tone).to_array());
    let shadow = hair_shadow_of(person, looks.hair);
    let loss = looks.hair_loss();
    let fingers = fingers(person, mesh);
    Some(
        mesh.colors
            .iter()
            .zip(&mesh.source)
            .zip(&mesh.positions)
            .map(|((c, &v), own)| {
                let v = v as usize;
                let part = person.regions()[v];
                let (along, end, round) = finger_at(&fingers, Vec3::from(*own));
                let at = Vec3::from(base[v]) * 100.0;
                let r = RegionSample { lips: f.lips[v], lids: f.lids[v], nose: f.nose[v], cheeks: f.cheeks[v], forehead: f.forehead[v], beard: f.beard[v], ears: f.ears[v], face: f.face[v] };
                let a = (skin_albedo(at, &r, &tone) * k).to_array();
                let colour = if part == Region::Hair {
                    let w = 0.85 * shadow(at) * (1.0 - loss.bare(at));
                    [0, 1, 2].map(|k| a[k] * (1.0 - w) + person.outfit.hair_color[k] * w)
                } else if part == Region::Skin {
                    // Blood shows at the knuckles and the finger tips.
                    let fold = if along > 0.5 && along < 2.4 { 1.0 - 2.4 * (along - along.round()).abs() } else { 0.0 };
                    let red = Vec3::ONE.lerp(Vec3::new(1.02, 0.80, 0.78), (0.55 * fold.max(0.0)).max(0.55 * ((end - 0.5) / 0.5).max(0.0))).to_array();
                    // Toenails keep their tint.
                    [0, 1, 2].map(|k| if along > 0.0 { 1.0 } else { c[k] / plain[k] } * a[k] * red[k])
                } else {
                    a
                };
                (colour, SkinPlace { at: own.map(|x| x * 100.0), zones: if r.face > 0.0 { [r.lips, r.nose, r.cheeks, r.lids] } else { [0.0, along, end, round] }, face: r.face })
            })
            .unzip(),
    )
}

/// A finger at rest: from the knuckle of the hand to the tip of the skin, and how far along its joints lie.
struct Finger {
    from: Vec3,
    way: Vec3,
    long: f32,
    joints: Vec<f32>,
    /// The way its nail looks.
    back: Vec3,
}

fn fingers(person: &Person, mesh: &PersonMesh) -> Vec<Finger> {
    let bone = |n: &str| {
        let i = (0..person.anatomy.bones().len()).find(|i| person.anatomy.bone_name(*i) == Some(n))?;
        let b = &person.anatomy.bones()[i];
        Some((Vec3::new(b.head[0], b.head[1], b.head[2]), Vec3::new(b.tail[0], b.tail[1], b.tail[2])))
    };
    // The nails of the mesh are tinted; each is a patch of its own, and the fingers lead to them.
    let plain = person.skin_albedo();
    let points = || mesh.positions.iter().map(|p| Vec3::from(*p));
    let mut left: Vec<Vec3> = mesh.colors.iter().zip(points()).filter(|(c, p)| p.y > 0.3 && (c[0] / c[1]) / (plain[0] / plain[1]) > 1.06).map(|(_, p)| p).collect();
    let mut nails = Vec::new();
    while let Some(&seed) = left.first() {
        let near = |c: Vec3| { let v: Vec<Vec3> = left.iter().copied().filter(|p| p.distance(c) < 0.015).collect(); v.iter().sum::<Vec3>() / v.len().max(1) as f32 };
        let c = near(near(seed));
        nails.push(c);
        left.retain(|p| *p != seed && p.distance(c) >= 0.017);
    }
    let mut pairs = Vec::new();
    for side in ["L", "R"] {
        for k in 1..=5 {
            let Some(((from, _), (last, end))) = bone(&format!("finger_proximal_{k}.{side}")).zip(bone(&format!("finger_distal_{k}.{side}"))) else { continue };
            let middle = bone(&format!("finger_middle_{k}.{side}"));
            let bones = from.distance(end).max(1e-6);
            let joints: Vec<f32> = middle.iter().map(|m| m.0).chain([last]).map(|j| from.distance(j) / bones).collect();
            pairs.extend(nails.iter().map(|n| (n.distance(end), (k, side), from, joints.clone(), *n)));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut who, mut taken): (Vec<_>, Vec<Vec3>) = Default::default();
    let mut all = Vec::new();
    for (off, name, from, joints, nail) in pairs {
        if off > 0.06 || who.contains(&name) || taken.contains(&nail) {
            continue;
        }
        who.push(name);
        taken.push(nail);
        // The nail lies on the finger: its middle is that of the skin all round there.
        let ahead = (nail - from).normalize_or_zero();
        let (sum, n) = points().filter(|p| p.distance(nail) < 0.019 && (*p - nail).dot(ahead).abs() < 0.004).fold((Vec3::ZERO, 0.0f32), |(s, n), p| (s + p, n + 1.0));
        let way = (sum / n.max(1.0) - from).normalize_or(ahead);
        let up: Vec3 = points().zip(&mesh.normals).filter(|(p, _)| p.distance(nail) < 0.004).map(|(_, n)| Vec3::from(*n)).sum();
        let long = points().filter(|p| p.distance(nail) < 0.02).map(|p| (p - from).dot(way)).fold(0.0, f32::max);
        all.push(Finger { from, way, back: up.reject_from_normalized(way).normalize_or(Vec3::Y), long, joints });
    }
    all
}

/// How far along a finger `p` (metres, at rest) is, as [`SkinPlace::zones`] counts it, how far past
/// the last joint, and how far round from the nail.
fn finger_at(fingers: &[Finger], p: Vec3) -> (f32, f32, f32) {
    fingers
        .iter()
        .filter_map(|f| {
            let t = (p - f.from).dot(f.way);
            let off = (p - f.from - f.way * t).length();
            (off < 0.028 && t > 0.008 && t < f.long + 0.01).then(|| {
                let t = (t / f.long).min(1.0);
                let ends = if f.joints.len() > 1 { [0.0, f.joints[0], f.joints[1], 1.0] } else { [0.0, f.joints[0], 1.0, 1.0] };
                let marks = if f.joints.len() > 1 { [0.0, 1.0, 2.0, 2.9] } else { [0.0, 1.0, 1.7, 1.7] };
                let k = (0..2).find(|k| t < ends[k + 1]).unwrap_or(2);
                let along = marks[k] + (marks[k + 1] - marks[k]) * (t - ends[k]) / (ends[k + 1] - ends[k]).max(1e-6);
                let last = f.joints[f.joints.len() - 1];
                let out = (p - f.from).reject_from_normalized(f.way);
                (off, (along, ((t - last) / (1.0 - last)).clamp(0.0, 1.0), out.angle_between(f.back) / std::f32::consts::PI))
            })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or((0.0, 0.0, 1.0), |(_, at)| at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_is_valid() {
        let m = naga::front::wgsl::parse_str(SKIN_NEAR_WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(SKIN_NEAR_WGSL)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&m).unwrap();
    }

    #[test]
    fn lips_are_redder_than_the_forehead() {
        use foreplay_people::PoseSpec;
        let c = crate::face_cast::cast_member("Luca").unwrap();
        let person = crate::face_cast::cast_person(c).unwrap();
        let mesh = person.mesh(&person.pose(&PoseSpec::rest()).unwrap());
        let (colours, places) = skin_near(&person, &c.params(), &mesh).unwrap();
        assert_eq!(places.len(), mesh.positions.len());
        let red = |pick: &dyn Fn(&SkinPlace) -> bool| {
            let some: Vec<f32> = colours.iter().zip(&places).filter(|(_, p)| pick(p)).map(|(c, _)| c[0] / c[1]).collect();
            assert!(!some.is_empty());
            some.iter().sum::<f32>() / some.len() as f32
        };
        // Each hand has fingers with joints and tips, and backs to them.
        for side in [-1.0, 1.0] {
            assert!(places.iter().any(|p| p.face == 0.0 && p.zones[1] > 2.4 && p.zones[2] > 0.6 && p.zones[3] < 0.15 && p.at[0] * side > 60.0));
        }
        let nails = fingers(&person, &mesh);
        assert_eq!(nails.len(), 10);
        for f in &nails {
            println!("{:?} long {:.3} joints {:?} back {:.2}", f.from, f.long, f.joints, f.back);
        }
        assert!(red(&|p| p.face > 0.0 && p.zones[0] > 0.8) > 1.1 * red(&|p| p.face > 0.8 && p.at[1] > 166.0));
    }
}
