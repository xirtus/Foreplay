//! The animal without its skin: every muscle a belly of its own between white
//! sinews, whole and nowhere opened.

use super::shapes::{net, rise};
use super::{Layer, Point, Stuff, soft_min};
use crate::coat::{noise, smooth};
use crate::flesh::{each, facing, field};
use crate::plan::{Flesh, Plan};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::collections::HashMap;

/// Skin without hair, metres to the hip height.
const SKIN: f32 = 0.0036;

impl Plan {
    /// Its flesh as one closed surface: the muscles outside, and the wall of
    /// chest and belly within.
    ///
    /// `Point::on` runs across the fibres of the muscle it lies on and along them,
    /// in metres. `Point::colour` holds three shares instead of a colour: how
    /// red it is (where it is not, it is sinew), how deep it lies between two muscles, and a number of its
    /// own for each muscle.
    pub fn flayed(&self, cell: f32) -> Vec<Layer> {
        let k = self.skin.size;
        let mut plan = self.clone();
        plan.scale(1.0 / k);
        plan.skin.size = 1.0;
        let (cell, hip, seed) = (cell / k, plan.hip, plan.seed);
        let hollow = plan.hollow();
        let muscles = plan.muscles();
        let skin = SKIN * hip;
        let [ribs, loin] = hollow.count();
        let (z0, z1) = (hollow.z(ribs + loin + 1.5), hollow.z(0.4));
        // How far inside the belly or chest: never nearer to the skin than a wall is thick.
        let within = |p: Vec3, out: f32| {
            let ends = (p.z - z0).min(z1 - p.z);
            if ends < -0.05 {
                return ends;
            }
            let [low, top] = hollow.rise(p.z);
            let y = ((p.y - low) / (top - low)).clamp(0.02, 0.98);
            let r = 0.025;
            soft_min(soft_min(hollow.wall(p.z, y) - p.x.abs(), p.y - low, r), soft_min(top - p.y, ends, r), r).min(-out - skin - 0.013 * hip)
        };
        let all = &plan.flesh;
        let (low, high) = all.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), f| {
            let r = Vec3::splat(f.ra.max(f.rb) * f.wide.max(1.0) + f.soft.abs());
            (a.min(f.a.min(f.b) - r), b.max(f.a.max(f.b) + r))
        });
        let solid = |near: &[Flesh], p: Vec3| {
            let out = field(near, p);
            (out + skin).max(within(p, out))
        };
        let (points, faces) = net(
            (low - 3.0 * cell, high + 3.0 * cell),
            cell,
            |middle, reach| {
                let near: Vec<Flesh> = all.iter().filter(|f| f.distance(middle) < 1.4 * reach + f.soft.abs() + 0.07).copied().collect();
                let near = if near.is_empty() { all.clone() } else { near };
                (solid(&near, middle), near)
            },
            |near, p| solid(near, p),
        );
        // On which two muscles a place lies: the first, and how clear of the other.
        let on = |p: Vec3| {
            let (mut best, mut next) = ((f32::MAX, 0), f32::MAX);
            for (i, m) in muscles.iter().enumerate() {
                let far = m.fibre(p).1;
                if far < best.0 {
                    next = best.0;
                    best = (far, i);
                } else {
                    next = next.min(far);
                }
            }
            (best.1, best.0, next - best.0)
        };
        let made = each(points.len(), |i| {
            let mut p = points[i];
            let near: Vec<Flesh> = all.iter().filter(|f| f.distance(p) < 0.08 + f.soft.abs()).copied().collect();
            let near = if near.is_empty() { all.clone() } else { near };
            let f = |p: Vec3| solid(&near, p);
            let n = rise(p, 0.6 * cell, f);
            p -= n * (f(p) / n.length_squared().max(0.3)).clamp(-cell, cell);
            let n = n.normalize_or(Vec3::Y);
            let inner = (field(&near, p) + skin) < -0.004 * hip;
            if inner {
                return (p, n, true, [0.0; 3], 0);
            }
            let (who, far, seam) = on(p);
            let m = &muscles[who];
            let red = m.redness(p);
            let sinew = smooth(0.42, 0.12, red);
            // What lies on no muscle is covered by a sheet.
            let red = red * (1.0 - 0.75 * smooth(1.3, 2.1, far));
            let groove = smooth(0.20, 0.0, seam);
            // Each belly stands out by itself, a groove runs where two meet.
            let round = (1.0 - far.min(1.0).powi(2)) * red;
            p += n * hip * (0.0052 * round - 0.0052 * groove - 0.0015 * sinew);
            (p, n, false, [red, groove, noise(vec3(who as f32 * 7.7, 0.0, 0.0), seed + 23) * 0.5 + 0.5], who)
        });
        let at: Vec<Vec3> = made.iter().map(|m| m.0).collect();
        let turned = facing(&at, &faces);
        let mut layers: Vec<Layer> = [Stuff::Meat, Stuff::Lining].map(|stuff| Layer { stuff, points: Vec::new(), faces: Vec::new() }).into();
        let mut ids: HashMap<(u32, usize), u32> = HashMap::new();
        for t in faces.chunks(3) {
            let inner = t.iter().filter(|&&i| made[i as usize].2).count() >= 2;
            // The fibres of a face are those of one muscle.
            let who = if inner { usize::MAX } else { t.iter().map(|&i| &made[i as usize]).find(|m| !m.2).map_or(0, |m| m.4) };
            for &i in t {
                let l = &mut layers[usize::from(inner)];
                let id = *ids.entry((i, who)).or_insert_with(|| {
                    let (p, n, _, shares, _) = made[i as usize];
                    let v = plan.dress(p, Vec3::Y);
                    let on = if inner {
                        vec2(p.z, p.y)
                    } else {
                        let ([along, side, _], _) = muscles[who].fibre(p);
                        vec2(side, along) * k
                    };
                    l.points.push(Point { pos: p * k, normal: turned[i as usize].normalize_or(n), colour: Vec3::from(shares), on, bones: v.bones, weights: v.weights });
                    l.points.len() as u32 - 1
                });
                l.faces.push(id);
            }
        }
        let _ = Vec2::ZERO;
        layers
    }
}
