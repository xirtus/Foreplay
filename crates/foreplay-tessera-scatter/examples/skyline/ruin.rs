// SPDX-License-Identifier: MPL-2.0
//! Fallen pieces after a fire: steel that sagged and melted, blocks that broke, bars that stick
//! out. Pieces of about one size share a few burnt shapes.

use std::collections::HashMap;

use bevy_math::DVec3;
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_polyamour::burnt::{broken, melted};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype};

use crate::city::mat;
use crate::house::{Scene, lod};

fn unit(mut h: u32) -> f64 {
    h = h.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
}

/// The scene's instances with the first `pieces` of them burnt where they left the place they
/// `stood` in.
pub fn wreck(s: &mut Scene, now: &[ScatterInstance], pieces: usize, stood: &[[[f32; 4]; 3]]) -> Vec<ScatterInstance> {
    let mut out = Vec::with_capacity(now.len() * 5 / 4);
    let mut made: HashMap<(u32, [i32; 3], u32), (u32, Option<u32>)> = HashMap::new();
    let (mut steel, mut blocks) = (0, 0);
    for (i, p) in now.iter().enumerate() {
        let moved = i < pieces && (0..3).any(|r| (0..4).any(|c| (p.m[r][c] - stood[i][r][c]).abs() > 0.05));
        let kind = s.protos[p.proto as usize].material;
        let metal = matches!(kind, mat::STEEL | mat::IRON | mat::ALUMINIUM | mat::BRASS);
        if !moved || !(metal || matches!(kind, mat::CONCRETE | mat::LIMESTONE | mat::GRANITE | mat::BRICK)) {
            out.push(*p);
            continue;
        }
        let col = |c: usize| DVec3::new(f64::from(p.m[0][c]), f64::from(p.m[1][c]), f64::from(p.m[2][c]));
        let scale = DVec3::new(col(0).length(), col(1).length(), col(2).length());
        // sizes a third apart share a shape
        let near = scale.to_array().map(|x| (x.max(1e-3).ln() / 0.36).round() as i32);
        let to = DVec3::from_array(near.map(|k| (f64::from(k) * 0.36).exp()));
        let variant = (unit(p.seed) * 4.0) as u32;
        let (id, bars) = *made.entry((p.proto, near, variant)).or_insert_with(|| {
            let l = &s.protos[p.proto as usize].lods[0];
            let mesh = PieceMesh { vertices: l.vertices.iter().map(|v| PieceVertex { pos: v.pos, normal: v.normal, uv: v.uv, edge: v.aux }).collect(), indices: l.indices.clone() };
            let seed = p.proto.wrapping_mul(31).wrapping_add(variant * 977);
            let mut keep = |lods: Vec<ScatterLod>, material: u32, two_sided: bool| {
                s.protos.push(ScatterPrototype { lods, material, two_sided });
                s.protos.len() as u32 - 1
            };
            if metal {
                // some lay at the edge of the fire, most in it
                let heat = [0.5, 0.8, 1.0, 1.0][variant as usize];
                let lods = [(0.16, 70.0f32), (0.6, 44.0), (9.0, 0.0)].map(|(fine, min_px)| lod(&melted(&mesh, to, heat, seed, fine), min_px));
                return (keep(lods.to_vec(), kind, true), None);
            }
            let harm = [0.35, 0.6, 0.8, 1.0][variant as usize];
            let made = [(0.15, 80.0f32), (0.6, 50.0), (9.0, 0.0)].map(|(fine, min_px)| (broken(&mesh, to, harm, seed, fine, kind == mat::CONCRETE), min_px));
            let bars = &made[0].0.1;
            let bars = (!bars.indices.is_empty()).then(|| keep(vec![lod(bars, 0.0)], mat::STEEL, false));
            (keep(made.iter().map(|(m, px)| lod(&m.0, *px)).collect(), kind, false), bars)
        });
        let mut q = *p;
        q.proto = id;
        for c in 0..3 {
            for r in 0..3 {
                q.m[r][c] = (f64::from(q.m[r][c]) / to[c]) as f32;
            }
        }
        out.push(q);
        if let Some(b) = bars {
            out.push(ScatterInstance { proto: b, ..q });
        }
        if metal { steel += 1 } else { blocks += 1 }
    }
    println!("ruin: {steel} pieces of metal burnt, {blocks} blocks broken, {} shapes", made.len());
    out
}
