// SPDX-License-Identifier: MPL-2.0
//! A camel that moves: the same skin hung on the bones of [`foreplay_fauna::Plan::camel`], and the
//! saddle of a racer, which stands before the hump with its rider's feet on the neck.

use super::{Camel, CamelSpec, Flesh, Part, grown, net, noise, skin, straps};
use bevy_math::{Quat, Vec3};
use foreplay_fauna::{Hide, Plan, Walker, bone};

/// Where the rider sits, in the camel's own axes at size 1: lowest point of the body on the seat.
pub const SEAT: Vec3 = Vec3::new(0.0, 2.055, 0.425);
/// Where the balls of the feet rest on the neck, left; the right one is its mirror image.
pub const STIRRUP: Vec3 = Vec3::new(0.115, 1.625, 0.965);

/// A camel on its bones.
#[derive(Clone, Debug)]
pub struct Ridden {
    pub camel: Camel,
    pub plan: Plan,
    pub size: f32,
    /// The points and normals of `camel` once more, with the bones each hangs on.
    pub hide: Hide,
}

/// Which bone each piece of flesh hangs on, in the order `grown` makes them.
fn bone_of(k: usize, plan: &Plan) -> usize {
    match k {
        0 | 1 | 6..=8 => bone::CHEST,
        2 | 4 | 5 => bone::LOIN,
        3 => bone::PELVIS,
        9 => bone::NECK,
        10..=12 => bone::NAPE,
        13..=21 => bone::HEAD,
        // left front, left hind, right front, right hind; seven pieces each
        22..=49 => {
            let l = plan.legs[[0, 2, 1, 3][(k - 22) / 7]];
            [l.upper, l.lower, l.cannon, l.cannon, l.foot, l.foot, l.foot][(k - 22) % 7]
        }
        _ => bone::TAIL,
    }
}

/// Skin slides: about the shoulders, the armpits and the flanks every point takes on a little of its
/// neighbours, over a hand's width, so that no fold tears.
fn spread(c: &Camel, bones: Vec<([u8; 4], [f32; 4])>, size: f32, cell: f32) -> Vec<([u8; 4], [f32; 4])> {
    const ALL: usize = 27;
    let mut much: Vec<[f32; ALL]> = bones
        .iter()
        .map(|(ids, w)| {
            let mut a = [0.0; ALL];
            ids.iter().zip(w).for_each(|(b, w)| a[*b as usize] += w);
            a
        })
        .collect();
    for _ in 0..((0.13 / cell).powi(2) as usize).clamp(4, 60) {
        let mut sum = vec![([0.0f32; ALL], 0.0f32); much.len()];
        for t in &c.triangles {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (a as usize, b as usize);
                for (a, b) in [(a, b), (b, a)] {
                    sum[a].0.iter_mut().zip(&much[b]).for_each(|(s, w)| *s += w);
                    sum[a].1 += 1.0;
                }
            }
        }
        for ((w, (s, n)), p) in much.iter_mut().zip(&sum).zip(&c.points) {
            let k = 0.6 * ((p.y / size - 0.80) / 0.20).clamp(0.0, 1.0) * ((1.05 - p.z / size) / 0.2).clamp(0.0, 1.0);
            if k > 0.0 && *n > 0.0 {
                w.iter_mut().zip(s).for_each(|(w, s)| *w += (s / n - *w) * k);
            }
        }
    }
    much.iter()
        .map(|a| {
            let mut order: [usize; ALL] = std::array::from_fn(|k| k);
            order.sort_by(|x, y| a[*y].total_cmp(&a[*x]));
            let sum: f32 = order[..4].iter().map(|&k| a[k]).sum();
            (std::array::from_fn(|k| order[k] as u8), std::array::from_fn(|k| a[order[k]] / sum))
        })
        .collect()
}

impl Ridden {
    pub fn new(spec: &CamelSpec) -> Self {
        // it is built standing square; the walker does the rest
        let (camel, flesh, low, size) = grown(&CamelSpec { walking: 0.0, stride: 0.0, ..*spec });
        let mut plan = Plan::camel(u64::from(spec.seed));
        plan.scale(size);
        let hang = |p: &Vec3, part: &Part| {
            let p = *p / size + Vec3::Y * low;
            // what is strapped on goes with the back and the head, never with a leg
            let worn = matches!(part, Part::Woven | Part::Rope | Part::Wood);
            let mut near: Vec<(usize, f32)> = Vec::new();
            for (k, f) in flesh.iter().enumerate() {
                let leg = (22..=49).contains(&k);
                let left = (22..=35).contains(&k);
                if leg && worn {
                    continue;
                }
                // a leg takes skin on its own side
                let across = if leg { (if left { -p.x } else { p.x } + 0.05).max(0.0) * 3.0 } else { 0.0 };
                let (b, d) = (bone_of(k, &plan), f.far(p) + across);
                match near.iter_mut().find(|n| n.0 == b) {
                    Some(n) => n.1 = n.1.min(d),
                    None => near.push((b, d)),
                }
            }
            near.sort_by(|a, b| a.1.total_cmp(&b.1));
            // thick flesh hands over slowly, a thin leg within a few centimetres
            let soft = 0.055 + 0.14 * ((p.y - 0.80) / 0.45).clamp(0.0, 1.0);
            let (mut ids, mut much) = ([0u8; 4], [0.0f32; 4]);
            for (i, (b, d)) in near.iter().take(4).enumerate() {
                ids[i] = *b as u8;
                much[i] = (1.0 - (d - near[0].1) / soft).max(0.0).powi(2);
            }
            let sum: f32 = much.iter().sum();
            (ids, much.map(|w| w / sum))
        };
        let bones: Vec<_> = camel.points.iter().zip(&camel.parts).map(|(p, part)| hang(p, part)).collect();
        let bones = spread(&camel, bones, size, spec.cell);
        let hide = Hide { points: camel.points.clone(), normals: camel.normals.clone(), bones };
        Self { camel, plan, size, hide }
    }

    /// Turn and place of the chest against the standing camel: for whoever sits on it.
    pub fn chest(&self, pose: &[(Quat, Vec3)]) -> (Quat, Vec3) {
        let (turn, start) = pose[bone::CHEST];
        (turn, start - turn * self.plan.bones[bone::CHEST].head)
    }

    pub fn walker(&self, at: Vec3, yaw: f32) -> Walker {
        Walker::new(&self.plan, at, yaw)
    }
}

fn slab(e: Vec3, round: f32) -> f32 {
    e.max(Vec3::ZERO).length() + e.max_element().min(0.0) - round
}

/// A blanket on the withers and on it a wooden saddle: a dished seat, a high back, and a pommel to
/// hold on to.
pub(super) fn saddle(c: &mut Camel, f: &[Flesh], spec: &CamelSpec) {
    let v = Vec3::new;
    let from = c.points.len();
    let body = &f[..8];
    net(c, v(-0.45, 1.30, -0.05), v(0.45, 2.20, 0.86), spec.cell, &|p| {
        let d = skin(body, p);
        let wave = 0.010 * (p.z * 21.0).sin() * (p.y * 9.0).cos() + 0.010 * (noise(p * 7.0) - 0.5);
        // as thick as the grid can hold, most of it unseen under the skin
        let shell = (d - 0.034 - wave).max(0.022 - 1.9 * spec.cell - d);
        shell.max((1.52 - p.y + 0.03 * (p.z * 7.0).cos()).max((p.z - 0.42).abs() - 0.33))
    });
    let blanket = c.points.len();
    net(c, SEAT + v(-0.32, -0.28, -0.36), SEAT + v(0.32, 0.46, 0.40), spec.cell.min(0.02), &|p| {
        let q = p - SEAT;
        // the seat: a thick cushion on two boards, higher in front and behind
        let dish = 0.35 * q.z * q.z + 0.10 * q.x * q.x;
        let pad = slab(v(q.x.abs() - 0.155, (q.y + 0.055 - dish).abs() - 0.03, q.z.abs() - 0.17), 0.022);
        // boards down to the withers
        let boards = slab(v((q.x.abs() - 0.12 + 0.35 * (q.y + 0.05)).abs() - 0.012, (q.y + 0.15).abs() - 0.09, q.z.abs() - 0.15), 0.010);
        // the back: a leaf that leans away and narrows to its tip
        let wide = 0.135 * (1.0 - ((q.y - 0.02) / 0.24).clamp(0.0, 1.0).powi(2)).sqrt();
        let leaf = slab(v(q.x.abs() - wide, (q.y - 0.09).abs() - 0.15, (q.z + 0.235 + 0.22 * q.y).abs() - 0.008), 0.012);
        // the pommel: a post with a cross
        let post = (v(q.x, 0.0, q.z - 0.215 - 0.10 * q.y).length() - 0.022).max((q.y - 0.09).abs() - 0.19);
        let arm = (v(0.0, q.y - 0.235, q.z - 0.24).length() - 0.020).max(q.x.abs() - 0.10);
        pad.min(boards).min(leaf).min(post).min(arm)
    });
    for i in from..c.points.len() {
        let (p, q) = (c.points[i], c.points[i] - SEAT);
        let wood = i >= blanket && !(q.x.abs() < 0.19 && (q.y + 0.055).abs() < 0.075 && q.z.abs() < 0.20);
        c.uv.push([p.z + 0.5, p.x.atan2(p.y - 1.45) * 0.45 + 1.0]);
        c.parts.push(if wood { Part::Wood } else { Part::Woven });
        c.colors.push(if wood { [0.26, 0.10, 0.05] } else { [0.3, 0.05, 0.04] });
    }
    // the ropes go round the belly and not round a thigh
    let trunk: Vec<Flesh> = f.iter().enumerate().filter(|(k, _)| !(22..=49).contains(k)).map(|(_, f)| *f).collect();
    straps(c, &trunk);
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_fauna::Intent;

    #[test]
    fn it_gallops_in_one_piece() {
        let r = Ridden::new(&CamelSpec { racing: true, cell: 0.05, ..Default::default() });
        assert!(r.hide.bones.iter().all(|(_, w)| (w.iter().sum::<f32>() - 1.0).abs() < 1e-3));
        for speed in [1.4, 5.0, 12.0] {
            let mut w = r.walker(Vec3::ZERO, 0.0);
            let mut out = vec![Vec3::ZERO; r.camel.points.len()];
            for _ in 0..900 {
                w.step(1.0 / 60.0, &Intent::go(speed), |_| 0.0);
            }
            let (mut torn, mut deep, mut at) = (0.0f32, 0.0f32, (Vec3::ZERO, Part::Fur));
            for _ in 0..60 {
                w.step(1.0 / 60.0, &Intent::go(speed), |_| 0.0);
                r.hide.posed(&r.plan.bones, &w.pose(), |i, p, _| out[i] = p);
                for t in &r.camel.triangles {
                    for (a, b) in [(t[0] as usize, t[1] as usize), (t[1] as usize, t[2] as usize)] {
                        let more = out[a].distance(out[b]) - r.camel.points[a].distance(r.camel.points[b]);
                        if more > torn {
                            (torn, at) = (more, (r.camel.points[a], r.camel.parts[a]));
                        }
                    }
                }
                deep = deep.max(-out.iter().map(|p| p.y).fold(f32::MAX, f32::min));
            }
            println!("{speed} m/s: an edge grows by {torn:.3} m at {at:.2?}, a foot goes {deep:.3} m into the ground");
            assert!(torn < 0.22 && deep < 0.05);
        }
    }
}
