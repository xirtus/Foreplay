// SPDX-License-Identifier: MPL-2.0
//! The wild grass that covers a map by itself.

use super::{chance, painted, shade};
use bevy_math::Vec3;
use foreplay_bouquet::{Grown, Lod, Part, Skin, grain};
use foreplay_flora::grass::{GrassLod, GrassPatch, GrassPose, GrassSpecies};

/// A few different clumps of three grasses.
pub(crate) fn clumps() -> Vec<Grown> {
    let all = [GrassSpecies::KentuckyBluegrass, GrassSpecies::RedFescue, GrassSpecies::TuftedHairGrass];
    all.into_iter().flat_map(|sp| (0..3).map(move |i| clump(sp, i * 77 + 5))).collect()
}

fn clump(sp: GrassSpecies, seed: u64) -> Grown {
    let (tall, tufts, dry, wide) = (1.5, 13u32, 0.22f32, 1.0);
    let level = |k: usize| {
        // from afar fewer and wider blades hide the same ground
        let (lod, share, fat) = [
            (GrassLod::Middle, 1.0, 1.0),
            (GrassLod::Middle, 0.55, 1.5),
            (GrassLod::Far, 0.8, 2.4),
            (GrassLod::Far, 0.35, 4.5),
        ][k];
        let mut out = Lod::default();
        for i in 0..(tufts as f32 * share).ceil() as u32 {
            let own = seed.wrapping_add(u64::from(i) * 7919);
            let (a, r) = (chance(i, own) * std::f32::consts::TAU, 0.27 * wide * chance(i + 50, own).sqrt() * f32::from(u8::from(i > 0)));
            let at = Vec3::new(a.cos() * r, 0.0, a.sin() * r);
            let k = tall * (0.75 + 0.5 * chance(i + 90, own));
            let straw = (dry + 0.35 * (chance(i + 130, own) - 0.5) * (dry * 4.0).min(1.0)).clamp(0.0, 1.0);
            let m = GrassPatch::grow(sp, own).mesh(lod, GrassPose { senescence: straw, ..GrassPose::default() });
            let first = out.vertices.len() as u32;
            let blade = m.vertices.chunk_by(|a, b| a.blade_id == b.blade_id);
            for b in blade {
                // widen each blade about its own middle line
                let rows: Vec<Vec3> = b.iter().map(|v| Vec3::from(v.position)).collect();
                for (v, p) in b.iter().zip(&rows) {
                    let same: Vec<&Vec3> = b.iter().zip(&rows).filter(|(w, _)| w.uv[1].to_bits() == v.uv[1].to_bits()).map(|(_, q)| q).collect();
                    let mid = same.iter().copied().sum::<Vec3>() / same.len() as f32;
                    let q = mid + (*p - mid) * fat;
                    let dark = 0.4 + 0.6 * (q.y / 0.12).clamp(0.0, 1.0);
                    out.vertices.push(painted(at + q * k, Vec3::from(v.normal), shade(v.color, dark)));
                }
            }
            out.indices.extend(m.indices.iter().map(|i| i + first));
        }
        out
    };
    let mut p = Part::once((0..4).map(level).collect(), Skin { rough: 0.6, glow: 0.4, sway: 0.06, ..Skin::new("turf", grain::LEAF) });
    p.two_sided = true;
    Grown::of(vec![p], 0.03)
}
