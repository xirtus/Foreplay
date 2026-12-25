// SPDX-License-Identifier: MPL-2.0
//! Flowers at the ends of the shoots of a flowering shrub.
//!
//! Measured: the coloured leaves round a bougainvillea's flowers are 2.5 to 3.5 by 2 cm, their
//! tube 2 cm (Flora of China); a hibiscus flower is 7.5 to 15 cm across (NC State Extension).
//! That a bougainvillea has three of them to a flower is textbook; how many flowers a bush carries
//! at once is judged from pictures.
use super::mesh::{Field, LandMesh, LandVertex, Tissue};
use super::style::{Dial, Style};
use super::{LandLod, LandPlant};
use crate::grow::TreeModel;
use crate::rng::vnoise;
use crate::splat::oct_decode_cpu;
use bevy_math::Vec3;

/// Adds the flowers and gives back how much of the room for leaves they left.
pub(super) fn grow(
    out: &mut LandMesh,
    m: &TreeModel,
    style: &Style,
    field: &Field,
    lod: LandLod,
    room: usize,
) -> usize {
    let bracts = match style.plant() {
        LandPlant::Bougainvillea => true,
        LandPlant::Hibiscus => false,
        _ => return room,
    };
    let much = style.at(Dial::Opening);
    let start = out.vertices.len();
    // sites far out on the crown, in patches: a bush never flowers evenly
    let sites = m.leaves.iter().enumerate().filter(|(i, l)| {
        let p = Vec3::from(l.pos) / m.height;
        let ao = ((l.rank_ao >> 16) & 255) as f32 / 255.0;
        let patch = vnoise(p.x * 4.0 + p.y * 2.7, p.z * 4.0 - p.y * 1.9, 71);
        let dice = (*i as f32 * 0.618_034).fract();
        let odds = if bracts {
            (0.30 + ao * 0.9 + (patch - 0.5) * 1.8 - 0.35).clamp(0.0, 1.0) * much
        } else {
            (ao - 0.35).max(0.0) * much * 0.075
        };
        dice < odds
    });
    let sites: Vec<_> = sites.map(|(i, l)| (i, l)).collect();
    // each site is a spray of several flowers near by
    let each = if bracts { 5 } else { 1 };
    let all = sites.len() * each;
    let corners = match (bracts, lod) {
        (true, LandLod::Near) => 15,
        (true, LandLod::Middle) => 12,
        (true, _) => 4,
        (false, LandLod::Near) => 5 * 7 + 12,
        (false, LandLod::Middle) => 5 * 4 + 6,
        (false, _) => 5,
    };
    let shown = all.min((room * if bracts { 2 } else { 1 } / 5 / corners).max(1));
    if all == 0 {
        return room;
    }
    // fewer of them are larger ones
    let cover = (all as f32 / shown as f32).sqrt().min(9.0);
    let grown = field.size.powf(if field.size < 1.0 { 0.15 } else { 0.4 });
    let size = style.at(Dial::FlowerSize) * grown * cover;
    for k in 0..shown {
        let (i, leaf) = sites[k * sites.len() / shown];
        let dice = |n: u32| ((i * 7 + k * 13) as f32 * 0.618_034 + n as f32 * 0.414_214).fract();
        let mut foot = Vec3::from(leaf.pos);
        let axis = oct_decode_cpu(leaf.axis);
        let normal = oct_decode_cpu(leaf.normal);
        let outward = Vec3::new(foot.x, 0.3 * m.height, foot.z).normalize_or(Vec3::Y);
        let mut to = (axis * 0.5 + outward * 0.8 + normal * 0.3).normalize_or(Vec3::Y);
        let jitter = Vec3::new(dice(1) - 0.5, dice(2) - 0.5, dice(3) - 0.5);
        if bracts {
            foot += jitter * 0.14 + to * 0.03;
        } else {
            foot += to * 0.05;
        }
        to = (to + jitter * 0.9).normalize_or(to);
        let at = field.at(foot);
        let to = field.along(foot, to).normalize_or(to);
        let ao = ((leaf.rank_ao >> 16) & 255) as f32 / 255.0;
        let shade = 0.45 + 0.55 * ao;
        if bracts {
            trio(out, lod, at, to, 0.033 * size, dice(4), shade * (0.85 + 0.3 * dice(5)), dice(6));
        } else {
            wheel(out, lod, at, to, 0.058 * size, dice(4), Vec3::new(0.62, 0.020, 0.018) * shade * (0.9 + 0.2 * dice(5)));
        }
    }
    room.saturating_sub(out.vertices.len() - start).max(room / 3)
}

pub(super) struct Paint {
    pub colour: Vec3,
    pub glow: f32,
    pub tissue: Tissue,
}

pub(super) fn put(out: &mut LandMesh, at: Vec3, normal: Vec3, leaf: [f32; 2], p: &Paint, light: f32) -> u32 {
    out.vertices.push(LandVertex {
        position: at.to_array(),
        normal: normal.normalize_or(Vec3::Y).to_array(),
        color: (p.colour * light).to_array(),
        leaf,
        glow: p.glow,
        tissue: p.tissue,
    });
    out.vertices.len() as u32 - 1
}

/// Three papery bracts that stand together like a lantern.
#[allow(clippy::too_many_arguments)]
pub(super) fn trio(out: &mut LandMesh, lod: LandLod, at: Vec3, to: Vec3, long: f32, turn: f32, shade: f32, hue: f32) {
    let paint = Paint {
        colour: Vec3::new(0.60, 0.028, 0.25).lerp(Vec3::new(0.70, 0.045, 0.40), hue) * shade,
        glow: 0.6,
        tissue: Tissue::Petal,
    };
    let across = to.any_orthonormal_vector();
    let other = to.cross(across);
    if lod >= LandLod::Far {
        // one kite for the three
        let a = turn * std::f32::consts::TAU;
        let side = across * a.cos() + other * a.sin();
        let (l, r) = (at + to * long * 0.5 - side * long * 0.8, at + to * long * 0.5 + side * long * 0.8);
        let face = to.cross(side) * 0.4 + to;
        let q = [
            put(out, at, face, [0.0, 0.0], &paint, 0.7),
            put(out, l, face - side * 0.4, [-1.0, 0.5], &paint, 1.0),
            put(out, r, face + side * 0.4, [1.0, 0.5], &paint, 1.0),
            put(out, at + to * long * 1.2, face, [0.0, 1.0], &paint, 1.1),
        ];
        out.indices.extend([q[0], q[1], q[2], q[1], q[3], q[2]]);
        return;
    }
    for b in 0..3 {
        let a = (turn + b as f32 / 3.0) * std::f32::consts::TAU;
        let away = across * a.cos() + other * a.sin();
        let side = to.cross(away);
        let along = (to * 0.80 + away * 0.60).normalize();
        let face = away * 0.80 - to * 0.60;
        let wide = long * 0.33;
        let foot = put(out, at, face, [0.0, 0.0], &paint, 0.55);
        let mid = at + along * long * 0.42;
        let l = put(out, mid - side * wide - face * wide * 0.35, face - side * 0.5, [-1.0, 0.42], &paint, 1.0);
        let r = put(out, mid + side * wide - face * wide * 0.35, face + side * 0.5, [1.0, 0.42], &paint, 1.0);
        let tip = put(out, at + along * long + face * long * 0.10, face, [0.0, 1.0], &paint, 1.1);
        if lod == LandLod::Near {
            // a rib along the middle
            let rib = put(out, mid + face * wide * 0.12, face, [0.0, 0.42], &paint, 0.88);
            out.indices.extend([foot, l, rib, foot, rib, r, l, tip, rib, rib, tip, r]);
        } else {
            out.indices.extend([foot, l, r, l, tip, r]);
        }
    }
}

/// A flower like a hibiscus: five overlapping petals and the long column in the middle.
pub(super) fn wheel(out: &mut LandMesh, lod: LandLod, at: Vec3, to: Vec3, long: f32, turn: f32, colour: Vec3) {
    let red = Paint {
        colour,
        glow: 0.4,
        tissue: Tissue::Petal,
    };
    let across = to.any_orthonormal_vector();
    let other = to.cross(across);
    let round = |a: f32| across * a.cos() + other * a.sin();
    let part = std::f32::consts::TAU / 5.0;
    let from = turn * part;
    if lod >= LandLod::Far {
        // a shallow cup with five sides
        let rim: Vec<u32> = (0..5)
            .map(|i| {
                let away = round(from + i as f32 * part);
                put(out, at + (away * 0.95 + to * 0.35) * long, to + away * 0.3, [0.0, 1.0], &red, 1.0)
            })
            .collect();
        for i in 1..4 {
            out.indices.extend([rim[0], rim[i], rim[i + 1]]);
        }
        return;
    }
    let near = lod == LandLod::Near;
    for i in 0..5 {
        let away = round(from + i as f32 * part);
        // each petal lies over the next with one edge
        let side = to.cross(away) + to * 0.16;
        let face = to * 0.85 - away * 0.35;
        let spot = |x: f32, z: f32, lift: f32| {
            at + (away * (0.94 * z) + to * (0.30 * z.sqrt() - 0.18 * z * z * z + lift) + side * x) * long
        };
        let foot = put(out, spot(0.0, 0.03, 0.0), face, [0.0, 0.0], &red, 0.30);
        if near {
            let l = put(out, spot(-0.42, 0.60, 0.05), face - side * 0.3, [-0.8, 0.6], &red, 0.95);
            let m = put(out, spot(0.0, 0.62, 0.0), face, [0.0, 0.6], &red, 0.85);
            let r = put(out, spot(0.42, 0.60, 0.05), face + side * 0.3, [0.8, 0.6], &red, 0.95);
            let a = put(out, spot(-0.36, 0.95, -0.03), face + away * 0.3, [-0.7, 0.95], &red, 1.1);
            let b = put(out, spot(0.03, 1.04, 0.03), face + away * 0.3, [0.0, 1.0], &red, 1.05);
            let c = put(out, spot(0.36, 0.94, -0.02), face + away * 0.3, [0.7, 0.95], &red, 1.1);
            out.indices.extend([foot, l, m, foot, m, r, l, a, m, a, b, m, m, b, c, m, c, r]);
        } else {
            let l = put(out, spot(-0.44, 0.75, 0.0), face - side * 0.3, [-0.8, 0.7], &red, 1.0);
            let t = put(out, spot(0.0, 1.04, 0.0), face, [0.0, 1.0], &red, 1.05);
            let r = put(out, spot(0.44, 0.75, 0.0), face + side * 0.3, [0.8, 0.7], &red, 1.0);
            out.indices.extend([foot, l, t, foot, t, r]);
        }
    }
    let gold = Paint {
        colour: Vec3::new(0.70, 0.42, 0.045),
        glow: 0.1,
        tissue: Tissue::Heart,
    };
    // the column, thin and bent, yellow with pollen at its end
    let sides = if near { 4 } else { 3 };
    let bent = (to + across * 0.25).normalize();
    let rings: &[(f32, f32)] = if near { &[(0.0, 0.035), (0.55, 0.028), (0.92, 0.060)] } else { &[(0.0, 0.05), (0.9, 0.06)] };
    let first = out.vertices.len() as u32;
    for &(z, r) in rings {
        for s in 0..sides {
            let away = round(s as f32 / sides as f32 * std::f32::consts::TAU);
            put(out, at + (bent * z + away * r) * long, away, [0.0, z], if z > 0.5 { &gold } else { &red }, 1.0);
        }
    }
    for ring in 0..rings.len() as u32 - 1 {
        for s in 0..sides {
            let (a, b) = (first + ring * sides + s, first + ring * sides + (s + 1) % sides);
            out.indices.extend([a, a + sides, b, b, a + sides, b + sides]);
        }
    }
}
