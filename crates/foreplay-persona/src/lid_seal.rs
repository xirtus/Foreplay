// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Eyelids that meet and no more, with the skin above them folding down.
//!
//! A blink, a smile and raised cheeks each close the eye, and as plain shapes
//! they add up: the upper lid slid far past the lower one and showed as one
//! big smooth patch. Real lids stop where they touch, near the lower lid.
//!
//! There are two ways to shut an eye. Resting (a blink, sleep) the lid unrolls:
//! its crease opens out into one smooth dome, as scanned, and the movement
//! ends where the lids meet. Squeezed (a wink, pain) the ring
//! muscle pushes the skin above down over the lid in a single fold.

use bevy_math::Vec3;
use foreplay_people::FaceMuscles;

use crate::face_space::{EyeOpening, find_opening};

/// Lengths below are shares of the eye opening's width.
///
/// Crease over the upper lid's edge in an open eye ([`crate::lid_shape`]).
const CREASE: f32 = 0.105;
/// Lid to see under the fold when the ring muscle starts to squeeze, and at most.
const SHOWN: [f32; 2] = [0.30, 0.17];
/// How far over the upper lid's edge and under the lower one skin follows.
const OVER: f32 = 0.56;
const UNDER: f32 = 0.38;
/// Rise of the lower lid when the eye is shut: softly, and at most (shares of
/// the opening's height).
const RISE: [f32; 2] = [0.10, 0.42];
/// How far from its edge a lid's inner rim counts: hardly, but it is not the edge.
const RIM: f32 = 1e-4;
/// Steps along the opening.
const STEPS: usize = 32;

/// How hard the ring muscle of each eye of `m` pulls together, `[left, right]`,
/// 0 to 1. A wink takes far more of it than a blink: one eye does not shut
/// alone without the cheek and the brow helping.
#[must_use]
pub fn squeeze(m: &FaceMuscles) -> [f32; 2] {
    std::array::from_fn(|k| {
        let ring = m.orbicularis_oculi[k] + 0.4 * m.cheek_raiser[k] + 0.3 * m.levator_labii_alaeque_nasi[k];
        (ring + wink(m)[k] * 0.7).clamp(0.0, 1.0)
    })
}

/// How far each eye is shut beyond the other one.
#[must_use]
pub fn wink(m: &FaceMuscles) -> [f32; 2] {
    let shut = m.blink.map(|v| v.clamp(0.0, 1.0));
    [shut[0] - shut[1], shut[1] - shut[0]].map(|v| v.max(0.0))
}

/// A skin vertex near an eye.
#[derive(Debug, Clone, Copy)]
struct Follower {
    vertex: u32,
    /// Where it is in the calm face.
    still: Vec3,
    /// Along the opening: 0 inner corner, 1 outer.
    u: f32,
    /// Over the upper lid's edge (> 0) or under the lower one's (< 0).
    off: f32,
    /// 1 over the opening, fading out past its corners.
    beside: f32,
    /// How far the skin comes out when its own crease is pulled smooth.
    unroll: f32,
}

#[derive(Debug, Clone)]
struct Eye {
    side: f32,
    upper: Vec<u32>,
    lower: Vec<u32>,
    /// Edges of the lids at rest, heights over even steps.
    rest: [[f32; STEPS + 1]; 2],
    width: f32,
    followers: Vec<Follower>,
}

/// Holds the lids of a head to what lids can do. Built once per face.
#[derive(Debug, Clone)]
pub struct LidSeal {
    eyes: Vec<Eye>,
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Value of a curve over even steps at `u`.
fn at(line: &[f32; STEPS + 1], u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0) * STEPS as f32;
    let i = (x as usize).min(STEPS - 1);
    mix(line[i], line[i + 1], x - i as f32)
}

/// Height of a lid's edge over even steps between the corners.
fn heights(points: &[Vec3], ids: &[u32], along: impl Fn(Vec3) -> f32) -> [f32; STEPS + 1] {
    edge_line(ids.iter().map(|&i| points[i as usize]).map(|p| (along(p), p.y)).collect())
}

/// `(along, value)` points of an edge as a curve over even steps.
fn edge_line(mut m: Vec<(f32, f32)>) -> [f32; STEPS + 1] {
    m.sort_by(|a, b| a.0.total_cmp(&b.0));
    std::array::from_fn(|k| {
        let u = k as f32 / STEPS as f32;
        let k = m.partition_point(|q| q.0 < u).clamp(1, m.len() - 1);
        let (a, b) = (m[k - 1], m[k]);
        mix(a.1, b.1, ((u - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0))
    })
}

/// Finds the depth each upper lid vertex has once the crease is pulled out: a
/// plane through the skin around it, wide enough to pass over the crease.
fn unroll(mut all: Vec<Follower>) -> Vec<Follower> {
    const NEAR: f32 = 0.10;
    let mut upper: Vec<(f32, f32, f32)> =
        all.iter().filter(|f| f.off >= 0.0 && f.off.is_sign_positive()).map(|f| (f.u, f.off, f.still.z)).collect();
    upper.sort_by(|a, b| a.0.total_cmp(&b.0));
    for f in all.iter_mut().filter(|f| f.off.is_sign_positive()) {
        let from = upper.partition_point(|q| q.0 < f.u - 2.0 * NEAR);
        // Weighted least squares of z = a + b du + c doff.
        let mut m = bevy_math::DMat3::ZERO;
        let mut v = bevy_math::DVec3::ZERO;
        for q in upper[from..].iter().take_while(|q| q.0 < f.u + 2.0 * NEAR) {
            let (du, dv) = (f64::from(q.0 - f.u), f64::from(q.1 - f.off));
            let g = (-(du * du + dv * dv) / f64::from(NEAR * NEAR)).exp();
            let row = bevy_math::DVec3::new(1.0, du, dv);
            m += bevy_math::DMat3::from_cols(row * g, row * du * g, row * dv * g);
            v += row * f64::from(q.2 - f.still.z) * g;
        }
        if m.determinant().abs() > 1e-9 {
            // The edge itself stays, and so does the skin far above.
            let keep = smooth01(f.off / 0.05) * (1.0 - smooth01((f.off - 0.3) / 0.2));
            f.unroll = (m.inverse() * v).x as f32 * keep;
        }
    }
    all
}

impl LidSeal {
    /// `rest_cm` is the mean head of the mesh, `still` this face with calm
    /// open eyes.
    #[must_use]
    pub fn new(rest_cm: &[Vec3], faces: &[[u32; 3]], still: &[Vec3]) -> Self {
        let openings = [1.0, -1.0].map(|side| find_opening(rest_cm, faces, side));
        let eyes = openings.into_iter().flatten();
        Self { eyes: eyes.filter_map(|e| Eye::new(e, still)).collect() }
    }

    /// Settles the lids of `posed`. `squeeze` is how hard the ring muscle of
    /// each eye pulls together, `[left, right]`, 0 to 1.
    pub fn settle(&self, posed: &mut [Vec3], squeeze: [f32; 2]) {
        for eye in &self.eyes {
            eye.settle(posed, squeeze[usize::from(eye.side < 0.0)].clamp(0.0, 1.0));
        }
    }
}

impl Eye {
    fn new(e: EyeOpening, still: &[Vec3]) -> Option<Self> {
        if e.upper.len() < 3 || e.lower.len() < 3 {
            return None;
        }
        let ends = |k: fn(&[u32]) -> Option<&u32>| -> Option<Vec3> {
            Some(0.5 * (still[*k(&e.upper)? as usize] + still[*k(&e.lower)? as usize]))
        };
        let (inner, outer) = (ends(<[u32]>::first)?, ends(<[u32]>::last)?);
        let width = (outer.x - inner.x) * e.side;
        if width <= 0.0 {
            return None;
        }
        let along = |p: Vec3| (p.x - inner.x) * e.side / width;
        let rest = [&e.upper, &e.lower].map(|ids| heights(still, ids, along));
        let edge: std::collections::HashSet<u32> = e.upper.iter().chain(&e.lower).copied().collect();
        let back = inner.z.min(outer.z) - 0.5 * width;
        let followers = still
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let u = along(p);
                if !(-0.4..=1.4).contains(&u) || p.z < back {
                    return None;
                }
                let (over, under) = ((p.y - at(&rest[0], u)) / width, (at(&rest[1], u) - p.y) / width);
                let vertex = i as u32;
                let off = if edge.contains(&vertex) {
                    // Whichever edge it is part of.
                    if e.upper.contains(&vertex) { 0.0 } else { -0.0 }
                } else if over > 0.0 {
                    over
                } else if under > 0.0 {
                    -under
                } else if over > under {
                    // The inner rims of the lids lie between their edges, and
                    // go with the nearer one.
                    RIM
                } else {
                    -RIM
                };
                let near = off < OVER && off > -UNDER;
                let beside = 1.0 - smooth01((-u).max(u - 1.0) / 0.35);
                (near && beside > 0.0).then_some(Follower { vertex, still: p, u, off, beside, unroll: 0.0 })
            })
            .collect();
        let followers = unroll(followers);
        Some(Self { side: e.side, upper: e.upper, lower: e.lower, rest, width, followers })
    }

    fn settle(&self, posed: &mut [Vec3], squeeze: f32) {
        let w = self.width;
        let ends = |ids: &[u32]| (posed[ids[0] as usize], posed[ids[ids.len() - 1] as usize]);
        let (a, b) = (ends(&self.upper), ends(&self.lower));
        let (inner, outer) = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        let across = ((outer.x - inner.x) * self.side).max(0.2 * w);
        let along = |p: Vec3| (p.x - inner.x) * self.side / across;
        let up = heights(posed, &self.upper, along);
        let low = heights(posed, &self.lower, along);
        // How shut the eye is as a whole.
        let sum = |line: &[f32; STEPS + 1]| line.iter().sum::<f32>();
        let was = (sum(&self.rest[0]) - sum(&self.rest[1])).max(1e-9);
        let gone = 1.0 - (0..=STEPS).map(|i| (up[i] - low[i]).max(0.0)).sum::<f32>() / was;
        // The last slit closes everywhere at once: lids never meet in the
        // middle and leave the corners open.
        let slit = 1.0 - smooth01((gone - 0.65) / 0.17);
        let shut = smooth01((gone - 0.3) / 0.6);
        if shut <= 0.0 {
            return;
        }
        // Where the edges go: the lower one near its rest, the upper one down
        // to it at most.
        let new_low: [f32; STEPS + 1] = std::array::from_fn(|i| {
            let (rest, tall) = (self.rest[1][i], (self.rest[0][i] - self.rest[1][i]).max(0.0));
            let least = rest + tall * (RISE[0] + 0.2 * squeeze);
            mix(low[i], low[i].clamp(least, rest + tall * RISE[1]), shut)
        });
        let new_up: [f32; STEPS + 1] = std::array::from_fn(|i| {
            // Shut, the upper edge lies over the lower one, but for the
            // corners they share.
            let u = i as f32 / STEPS as f32;
            let inside = smooth01(u.min(1.0 - u) / 0.15);
            new_low[i] + slit * (up[i] - low[i]).max(0.0) - 0.012 * w * (1.0 - slit) * inside
        });
        // Shapes that add up push the upper lid past the lower one. It goes only
        // so far along its own way that they meet, which keeps its form.
        let (mut goes, mut has) = (0.0, 0.0);
        for i in 0..=STEPS {
            goes += (self.rest[0][i] - new_up[i]).max(0.0);
            has += (self.rest[0][i] - up[i]).max(0.0);
        }
        let part = (goes / has.max(1e-9)).min(1.0);
        let back = |f: &Follower, p: Vec3| {
            p.lerp(f.still, (1.0 - part) * shut * (1.0 - smooth01(f.off / OVER)))
        };
        let up = {
            let edge = self.followers.iter().filter(|f| f.off == 0.0 && f.off.is_sign_positive());
            edge_line(edge.map(|f| (f.u, back(f, posed[f.vertex as usize]).y)).collect())
        };
        let hard = smooth01(squeeze / 0.6);
        let shown = mix(SHOWN[0], SHOWN[1], smooth01(squeeze));
        let middle = 0.5 * (inner.y + outer.y);
        // Lids slide over the eyeball, so height changes depth too.
        let bulge = |u: f32, y: f32| {
            let r = 0.46 * w;
            let across = (u.clamp(0.0, 1.0) - 0.5) * w;
            (r * r - 0.5 * across * across - (y - middle).powi(2)).max(0.1 * r * r).sqrt()
        };
        // Shut, the two edges touch in depth too.
        let apart = {
            let (mut over, mut under) = (Vec::new(), Vec::new());
            for f in self.followers.iter().filter(|f| f.off == 0.0) {
                if f.off.is_sign_positive() {
                    let p = back(f, posed[f.vertex as usize]);
                    over.push((f.u, p.z + bulge(f.u, at(&new_up, f.u)) - bulge(f.u, p.y)));
                } else {
                    let p = posed[f.vertex as usize];
                    under.push((f.u, p.z + bulge(f.u, at(&new_low, f.u)) - bulge(f.u, p.y)));
                }
            }
            if over.len() < 2 || under.len() < 2 {
                return;
            }
            let (over, under) = (edge_line(over), edge_line(under));
            let line: [f32; STEPS + 1] = std::array::from_fn(|i| under[i] - over[i] + 0.004 * w * smooth01((i.min(STEPS - i)) as f32 / 5.0));
            line
        };
        for f in &self.followers {
            let p = posed[f.vertex as usize];
            let u = f.u;
            // Only the lid folds, not the skin past its corners.
            let fold = shut * (1.0 - smooth01((u - 0.82) / 0.30)) * (1.0 - smooth01((-0.02 - u) / 0.12));
            // The outer corner goes with the skin beside it.
            let on_line = smooth01(2.0 * shut) * (1.0 - smooth01((u - 0.82) / 0.14));
            let upper = f.off > 0.0 || (f.off == 0.0 && f.off.is_sign_positive());
            let (to, depth) = if upper {
                let q = back(f, p) + Vec3::Z * f.unroll * shut;
                let edge = at(&new_up, u);
                // The crease runs into the inner corner and past the outer one.
                let reach = 0.35 + 0.65 * smooth01(u / 0.35) * (1.0 - 0.45 * smooth01((u - 0.7) / 0.35));
                let crease = CREASE * (0.45 + 0.55 * smooth01(u / 0.4));
                let slid = q.y + (edge - at(&up, u)) * (1.0 - smooth01(f.off / OVER));
                let slid = mix(slid, edge + f.off * w, on_line * (1.0 - smooth01(f.off / 0.08)));
                let shown = shown * reach;
                let over = f.off - crease;
                let folded = if over < 0.0 {
                    edge + w * shown * f.off / crease
                } else {
                    mix(edge + w * (shown + over), q.y, smooth01(over / (OVER - crease)))
                };
                // Squeezed, the skin above hangs over the lid. The lid goes in
                // under it; the skin itself stays smooth, so there is one line.
                let run = smooth01((u - 0.05) / 0.25) * smooth01((1.15 - u) / 0.25);
                let under = smooth01(f.off / crease) * (1.0 - smooth01(over / 0.05));
                let depth = -run * w * hard * 0.024 * under;
                let y = mix(slid, folded, fold * hard);
                let own = fold * (1.0 - smooth01((f.off - crease) / (OVER - crease)));
                let touch = at(&apart, u) * own * (1.0 - smooth01(f.off / (2.4 * crease)));
                let x = mix(q.x, f.still.x, on_line * (1.0 - smooth01(f.off / 0.08)));
                (Vec3::new(x, y, q.z + (bulge(u, y) - bulge(u, q.y)) * shut), depth * fold + touch)
            } else {
                let follow = 1.0 - smooth01(-f.off / UNDER);
                // The edge itself lies right on its line, to leave no slit.
                let edge = on_line * (1.0 - smooth01(-f.off / 0.08));
                let y = mix(p.y + (at(&new_low, u) - at(&low, u)) * follow, at(&new_low, u) + f.off * w, edge);
                (Vec3::new(mix(p.x, f.still.x, edge), y, p.z + (bulge(u, y) - bulge(u, p.y)) * shut), 0.0)
            };
            posed[f.vertex as usize] += (to + Vec3::Z * depth - p) * f.beside;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_space::{EXPR_BLINK_LEFT, EXPR_BLINK_RIGHT};
    use foreplay_people::basis::Basis;

    /// The average face with its blink shapes at `amount`, before and after.
    fn blink(amount: f32) -> (LidSeal, Vec<Vec3>, Vec<Vec3>) {
        let b = Basis::builtin();
        let still: Vec<Vec3> = b.base.iter().map(|p| Vec3::from(*p)).collect();
        let rig = crate::people_bridge::face_rig().expect("face rig");
        let seal = LidSeal { eyes: rig.eyes.iter().filter_map(|e| Eye::new(e.clone(), &still)).collect() };
        assert_eq!(seal.eyes.len(), 2);
        let mut posed = still;
        for k in [EXPR_BLINK_LEFT, EXPR_BLINK_RIGHT] {
            for (&v, d) in b.expressions.index.iter().zip(&b.expressions.shapes[k]) {
                posed[v as usize] += Vec3::from(*d) * amount;
            }
        }
        let mut settled = posed.clone();
        seal.settle(&mut settled, [0.0; 2]);
        (seal, posed, settled)
    }

    /// Largest and smallest gap between the lids, shares of the eye's width.
    fn gaps(eye: &Eye, p: &[Vec3]) -> [f32; 2] {
        let x = |ids: &[u32], i: usize| p[ids[i] as usize].x * eye.side;
        let (a, b) = (x(&eye.lower, 0), x(&eye.lower, eye.lower.len() - 1));
        let along = |q: Vec3| (q.x * eye.side - a) / (b - a);
        let (up, low) = (heights(p, &eye.upper, along), heights(p, &eye.lower, along));
        let gap = (2..STEPS - 1).map(|i| (up[i] - low[i]) / eye.width);
        gap.fold([f32::MIN, f32::MAX], |g, v| [g[0].max(v), g[1].min(v)])
    }

    #[test]
    fn an_overdone_blink_stops_where_the_lids_touch() {
        let (seal, posed, settled) = blink(2.6);
        for eye in &seal.eyes {
            assert!(gaps(eye, &posed)[1] < -0.08, "nothing to stop: {:?}", gaps(eye, &posed));
            let [most, least] = gaps(eye, &settled);
            assert!(most < 0.02 && least > -0.04, "{most} {least}");
            // Near the lower lid, not down on the cheek.
            let mid = settled[eye.lower[eye.lower.len() / 2] as usize].y;
            assert!(mid >= at(&eye.rest[1], 0.5) - 0.02 * eye.width);
        }
    }

    #[test]
    fn the_inner_rim_goes_down_with_its_lid() {
        let b = Basis::builtin();
        let mut still: Vec<Vec3> = b.base.iter().map(|p| Vec3::from(*p)).collect();
        let rig = crate::people_bridge::face_rig().expect("face rig");
        // Upper edges a little higher than the rim behind them, as some have.
        for &v in rig.eyes.iter().flat_map(|e| &e.upper) {
            still[v as usize].y += 0.001;
        }
        for e in &rig.eyes {
            let eye = Eye::new(e.clone(), &still).unwrap();
            let mut posed = still.clone();
            for k in [EXPR_BLINK_LEFT, EXPR_BLINK_RIGHT] {
                for (&v, d) in b.expressions.index.iter().zip(&b.expressions.shapes[k]) {
                    posed[v as usize] += Vec3::from(*d) * 1.3;
                }
            }
            eye.settle(&mut posed, 0.0);
            let rim: Vec<&Follower> = eye.followers.iter().filter(|f| f.off.abs() == RIM && (0.2..0.8).contains(&f.u)).collect();
            assert!(!rim.is_empty());
            for f in rim {
                let line = 0.5 * (posed[e.lower[0] as usize].y + posed[e.lower[e.lower.len() - 1] as usize].y);
                assert!(posed[f.vertex as usize].y < line + 0.08 * eye.width, "a rim stays up");
            }
        }
    }

    #[test]
    fn open_eyes_are_left_alone() {
        let (_, posed, settled) = blink(0.1);
        assert_eq!(posed, settled);
    }

    #[test]
    fn a_wink_squeezes_and_a_blink_does_not() {
        let m = |blink| FaceMuscles { blink, ..FaceMuscles::default() };
        assert_eq!(squeeze(&m([1.0, 1.0])), [0.0; 2]);
        let one = squeeze(&m([1.0, 0.0]));
        assert!(one[0] > 0.5 && one[1] == 0.0, "{one:?}");
    }
}
