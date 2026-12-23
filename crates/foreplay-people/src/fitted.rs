// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clothes that sit on the skin: swimwear, underwear, leggings, tights, sports
//! tops, socks. They are cut out of the person's own skin along lines a cutter
//! would draw, and stay on it in every pose with no cloth solver:
//! [`Fitted::cut`] once, then [`Fitted::on`] whenever the person has moved.
//! Stretch cloth bridges the hollows of a body instead of following each one.

use crate::person::{Person, PersonError};
use crate::wardrobe::measure;
use bevy_math::{Vec2, Vec3};
use foreplay_drape::Measures;
use foreplay_drape::trim::normals;
use std::collections::HashMap;

/// The part over the chest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bodice {
    /// How far under the shoulder the neck reaches, in front and behind, metres.
    pub front: f32,
    pub back: f32,
    /// 1 a V, 2 a scoop, 5 nearly square.
    pub shape: f32,
    /// Width of the straps; 0 for none, straight round the chest.
    pub strap: f32,
    /// Share of the arm that is covered.
    pub sleeve: f32,
    /// Ends this far under the middle of the chest; 0 goes on to the waist.
    pub under: f32,
}

/// The part over the hips.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bottom {
    /// Top edge over the waist, metres (below 0: under it). Does not count on a one-piece.
    pub rise: f32,
    /// How high the leg is cut at the side, metres over the crotch.
    pub cut: f32,
    /// Share of the leg that is covered: over 0 the leg is cut straight across.
    pub leg: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub bodice: Option<Bodice>,
    pub bottom: Option<Bottom>,
    /// How far the cloth stands off at the hem of the leg: trunks hang a little.
    pub loose: f32,
    /// How firmly it bridges hollows, 0 to 1.
    pub firm: f32,
    pub thick: f32,
}

const SCOOP: Bodice = Bodice { front: 0.108, back: 0.19, shape: 2.2, strap: 0.034, sleeve: 0.0, under: 0.0 };
const SUIT: Fit = Fit { bodice: Some(SCOOP), bottom: Some(Bottom { rise: 0.0, cut: 0.165, leg: 0.0 }), loose: 0.0, firm: 0.8, thick: 0.0012 };

/// Cuts by name.
pub const FITS: [(&str, Fit); 17] = [
    // swimwear
    ("one-piece", SUIT),
    ("racing suit", Fit { bodice: Some(Bodice { front: 0.085, back: 0.13, strap: 0.045, ..SCOOP }), bottom: Some(Bottom { rise: 0.0, cut: 0.185, leg: 0.0 }), ..SUIT }),
    ("plunge one-piece", Fit { bodice: Some(Bodice { front: 0.140, back: 0.27, shape: 1.25, strap: 0.030, ..SCOOP }), bottom: Some(Bottom { rise: 0.0, cut: 0.200, leg: 0.0 }), ..SUIT }),
    ("strapless one-piece", Fit { bodice: Some(Bodice { strap: 0.0, front: 0.108, back: 0.17, ..SCOOP }), ..SUIT }),
    ("sporty bikini", Fit { bodice: Some(Bodice { front: 0.100, back: 0.15, under: 0.085, ..SCOOP }), bottom: Some(Bottom { rise: -0.070, cut: 0.150, leg: 0.0 }), ..SUIT }),
    ("bikini", Fit { bodice: Some(Bodice { front: 0.118, back: 0.215, shape: 1.4, strap: 0.018, under: 0.075, ..SCOOP }), bottom: Some(Bottom { rise: -0.090, cut: 0.165, leg: 0.0 }), ..SUIT }),
    ("bandeau bikini", Fit { bodice: Some(Bodice { strap: 0.0, front: 0.112, back: 0.20, under: 0.075, ..SCOOP }), bottom: Some(Bottom { rise: -0.090, cut: 0.160, leg: 0.0 }), ..SUIT }),
    ("high-waist bikini", Fit { bodice: Some(Bodice { front: 0.108, back: 0.20, shape: 3.0, strap: 0.028, under: 0.080, ..SCOOP }), bottom: Some(Bottom { rise: 0.020, cut: 0.165, leg: 0.0 }), ..SUIT }),
    ("swim trunks", Fit { bodice: None, bottom: Some(Bottom { rise: -0.085, cut: 0.0, leg: 0.19 }), loose: 0.026, firm: 1.0, thick: 0.0022 }),
    ("jammers", Fit { bodice: None, bottom: Some(Bottom { rise: -0.080, cut: 0.0, leg: 0.40 }), ..SUIT }),
    // underwear
    ("briefs", Fit { bodice: None, bottom: Some(Bottom { rise: -0.080, cut: 0.130, leg: 0.0 }), firm: 1.0, ..SUIT }),
    ("boxer briefs", Fit { bodice: None, bottom: Some(Bottom { rise: -0.080, cut: 0.0, leg: 0.15 }), firm: 1.0, ..SUIT }),
    ("bra top", Fit { bodice: Some(Bodice { front: 0.105, back: 0.19, shape: 2.4, strap: 0.024, under: 0.080, ..SCOOP }), bottom: None, ..SUIT }),
    // sport
    ("sports top", Fit { bodice: Some(Bodice { front: 0.105, back: 0.13, strap: 0.045, under: 0.110, ..SCOOP }), bottom: None, ..SUIT }),
    ("leggings", Fit { bodice: None, bottom: Some(Bottom { rise: 0.010, cut: 0.0, leg: 0.94 }), ..SUIT }),
    ("cycling shorts", Fit { bodice: None, bottom: Some(Bottom { rise: 0.0, cut: 0.0, leg: 0.42 }), ..SUIT }),
    ("rash guard", Fit { bodice: Some(Bodice { front: 0.030, back: 0.0, strap: 0.09, sleeve: 0.95, under: 0.34, ..SCOOP }), bottom: None, ..SUIT }),
];

/// A cut by name.
#[must_use]
pub fn fit(name: &str) -> Option<Fit> {
    FITS.iter().find(|f| f.0 == name).map(|f| f.1)
}

/// Stretch cloth cut for one person.
#[derive(Clone, Debug)]
pub struct Fitted {
    pub tris: Vec<[u32; 3]>,
    /// Corners on the flat cloth, metres: along x round the body, y up.
    pub flat: Vec<[Vec2; 3]>,
    /// Metres to the nearest border, per point.
    pub edge: Vec<f32>,
    /// Skin points each point lies between, and how much of each.
    from: Vec<([u32; 2], f32)>,
    /// How far each point stands off the skin.
    off: Vec<f32>,
    /// Neighbours, for [`Fit::firm`].
    next: Vec<Vec<u32>>,
    firm: f32,
    skin_tris: Vec<[u32; 3]>,
    /// Points on the hem and the two beside each along it.
    rim: Vec<(u32, [u32; 2])>,
    /// Metres inside the cloth, per point of the skin.
    cover: Vec<f32>,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Fit {
    /// Metres inside the garment (below 0: outside) at `p` of the skin, standing with the
    /// arms out and a little down.
    fn inside(&self, m: &Measures, [chest, fork]: [f32; 2], p: Vec3) -> f32 {
        let [shoulder, elbow, hip, knee, ankle] = m.joints;
        let x = p.x.abs();
        let side = Vec3::new(x, p.y, p.z);
        // the middle of the body, front to back
        let back = p.z < shoulder.z;
        let mut best = f32::MIN;
        // down the arm: 0 at the shoulder, 1 at the elbow
        let arm = elbow - shoulder;
        let far = (side - shoulder).dot(arm) / arm.length();
        // seen from the front, the armhole runs from the tip of the shoulder to the armpit
        let on_arm = far - 0.028 - 0.3 * (shoulder.y - 0.02 - p.y).max(0.0);
        let hand = x > shoulder.x + 0.10 && far > 0.10;
        if let Some(b) = self.bodice {
            let dip = if back { b.back } else { b.front };
            let low = shoulder.y - dip;
            let d = if b.strap <= 0.0 {
                // straight round, a little higher over the front
                (low + 0.018 * smooth(0.0, 0.09, x) - p.y).min(0.0 - far - 0.02)
            } else {
                let middle = 0.088 - 0.20 * (b.strap - 0.034).max(-0.02);
                let inner = middle - b.strap * 0.5;
                let up = shoulder.y + 0.06;
                let q = ((x / inner).powf(b.shape) + ((up - p.y).max(0.0) / (up - low)).powf(b.shape)).powf(1.0 / b.shape);
                // out of the scoop: inside where x or depth is beyond it
                let depth = (low - p.y).max(((x / inner).powf(b.shape) + ((up - p.y).max(0.0) / (up - low)).powf(b.shape) - 1.0).signum() * (q - 1.0).abs() * inner);
                let armhole = if b.sleeve > 0.0 {
                    (b.sleeve * 2.0 * arm.length() - far).min(1.0)
                } else {
                    // strap, then curving out under the arm
                    // a full chest is covered to its side: there the armhole runs further out
                    let full = smooth(0.02, 0.10, p.z - shoulder.z) * smooth(shoulder.y, shoulder.y - 0.13, p.y);
                    let edge = middle + b.strap * 0.5 + 0.075 * smooth(shoulder.y - 0.02, shoulder.y - 0.145, p.y) + 0.06 * full;
                    let under = smooth(shoulder.y - 0.105, shoulder.y - 0.150, p.y);
                    (edge - x).max(if hand { -1.0 } else { -0.05 + 0.10 * under }).min(-on_arm + 0.02)
                };
                depth.min(armhole)
            };
            let end = if b.under > 0.0 { p.y - (chest - b.under) } else { p.y - m.waist + 0.06 };
            best = best.max(d.min(end).min(m.neck - 0.012 - p.y).min(if hand && b.sleeve <= 0.0 { -0.05 } else { 1.0 }));
        }
        if let Some(b) = self.bottom {
            let one = self.bodice.is_some_and(|b| b.under <= 0.0);
            let top = if one { m.waist + 0.06 } else { m.waist + b.rise + 0.012 * smooth(0.02, 0.14, x) };
            let leg = if b.leg > 0.0 {
                let long = hip.y - ankle.y;
                p.y - (m.crotch + 0.02 - b.leg * (long - (hip.y - m.crotch)))
            } else {
                // from the gusset up to the side: hollow in front, full behind
                let wide = hip.x + 0.085;
                let t = ((x - 0.036) / (wide - 0.036)).clamp(0.0, 1.0);
                let line = fork + b.cut * if back { 0.30 * t + 0.70 * t.powf(3.0) } else { t.powf(0.80) } - if back { 0.022 * (t * (1.0 - t) * 4.0) } else { 0.0 };
                let slope = if back { 0.6 } else { b.cut / (wide - 0.036) };
                let d = (p.y - line) / (1.0 + slope * slope).sqrt();
                // between the legs only the gusset
                if x < 0.036 { d.max((0.036 - x).min(p.y - fork + 0.010)) } else { d }
            };
            let _ = knee;
            let d = (top - p.y).min(leg).min(if hand { -0.05 } else { 1.0 });
            best = best.max(d);
        }
        best
    }
}

impl Fitted {
    /// Cuts `f` for this person.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn cut(person: &Person, f: &Fit) -> Result<Self, PersonError> {
        let m = measure(person)?;
        let skin = crate::Dressed::new(person)?.skin().to_vec();
        let shoulder = m.joints[0];
        // where the chest stands out furthest
        let chest = skin.iter().filter(|p| p.x.abs() < 0.13 && p.y < shoulder.y - 0.06 && p.y > shoulder.y - 0.26).max_by(|a, b| a.z.total_cmp(&b.z)).map_or(shoulder.y - 0.15, |p| p.y);
        // where the legs part, on the middle line: thighs that touch do not count
        let fork = skin.iter().filter(|p| p.x.abs() < 0.0015 && p.y > m.joints[3].y && p.y < m.joints[2].y).map(|p| p.y).fold(f32::MAX, f32::min);
        let fork = if fork < f32::MAX { fork } else { m.crotch };
        let mut rest = skin.clone();
        let mut from: Vec<([u32; 2], f32)> = (0..skin.len() as u32).map(|i| ([i, i], 0.0)).collect();
        // every triangle in four, so that the lines of the cut come out round
        let mut mids: HashMap<[u32; 2], u32> = HashMap::new();
        let mut small = Vec::with_capacity(person.triangles().len() * 4);
        for t in person.triangles() {
            let [x, y, z] = [0, 1, 2].map(|k| {
                let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                *mids.entry([a, b]).or_insert_with(|| {
                    rest.push((skin[a as usize] + skin[b as usize]) * 0.5);
                    from.push(([a, b], 0.5));
                    rest.len() as u32 - 1
                })
            });
            small.extend([[t[0], x, z], [x, t[1], y], [z, y, t[2]], [x, y, z]]);
        }
        let mut field: Vec<f32> = rest.iter().map(|p| f.inside(&m, [chest, fork], *p)).collect();
        let cover = field[..skin.len()].to_vec();
        // the scissors do not follow every bump
        for _ in 0..4 {
            let mut round = vec![(0.0f32, 0u32); field.len()];
            for t in &small {
                for k in 0..3 {
                    let e = &mut round[t[k] as usize];
                    *e = (e.0 + field[t[(k + 1) % 3] as usize].clamp(-0.03, 0.03), e.1 + 1);
                }
            }
            field.iter_mut().zip(&round).for_each(|(v, (sum, n))| if *n > 0 && v.abs() < 0.025 { *v = *v * 0.5 + sum / *n as f32 * 0.5 });
        }
        let mut o = Self { tris: vec![], flat: vec![], edge: vec![], from: vec![], off: vec![], next: vec![], rim: vec![], firm: f.firm, skin_tris: person.triangles().to_vec(), cover };
        let long = m.joints[2].y - m.joints[4].y;
        // points used so far, and points on the line between two of them
        let mut used: HashMap<u32, u32> = HashMap::new();
        let mut line: HashMap<[u32; 2], u32> = HashMap::new();
        let mut at: Vec<Vec3> = vec![];
        for t in &small {
            let v = t.map(|i| field[i as usize]);
            if v.iter().all(|v| *v <= 0.0) || v.iter().any(|v| *v < -0.2) {
                continue;
            }
            let take = |o: &mut Self, at: &mut Vec<Vec3>, way: ([u32; 2], f32), p: Vec3, e: f32| {
                let hang = f.bottom.map_or(0.0, |b| if b.leg > 0.0 { smooth(m.crotch + 0.09, m.crotch - b.leg * 0.6 * long, p.y) } else { 0.0 });
                at.push(p);
                o.from.push(way);
                o.edge.push(e.max(0.0));
                o.off.push(f.thick * smooth(-0.0005, 0.0025, e) + 0.0010 + f.loose * hang);
                at.len() as u32 - 1
            };
            let mut poly: Vec<u32> = vec![];
            for k in 0..3 {
                let (i, j) = (k, (k + 1) % 3);
                let ends = [i, j].map(|k| {
                    let id = t[k];
                    *used.entry(id).or_insert_with(|| take(&mut o, &mut at, from[id as usize], rest[id as usize], field[id as usize]))
                });
                if v[i] > 0.0 {
                    poly.push(ends[0]);
                }
                if (v[i] > 0.0) != (v[j] > 0.0) {
                    let (a, b, s) = if ends[0] < ends[1] { (ends[0], ends[1], v[i] / (v[i] - v[j])) } else { (ends[1], ends[0], v[j] / (v[j] - v[i])) };
                    poly.push(*line.entry([a, b]).or_insert_with(|| { let p = at[a as usize].lerp(at[b as usize], s); take(&mut o, &mut at, ([a | MID, b], s), p, 0.0) }));
                }
            }
            for k in 1..poly.len().saturating_sub(1) {
                o.tris.push([poly[0], poly[k], poly[k + 1]]);
            }
        }
        let rest = at;
        o.next = vec![vec![]; rest.len()];
        for t in &o.tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if !o.next[a as usize].contains(&b) {
                    o.next[a as usize].push(b);
                }
                if !o.next[b as usize].contains(&a) {
                    o.next[b as usize].push(a);
                }
            }
        }
        let mut ends: HashMap<[u32; 2], u32> = HashMap::new();
        o.tris.iter().for_each(|t| (0..3).for_each(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); *ends.entry([a.min(b), a.max(b)]).or_default() += 1 }));
        let mut beside: HashMap<u32, Vec<u32>> = HashMap::new();
        ends.iter().filter(|e| *e.1 == 1).for_each(|([a, b], _)| { beside.entry(*a).or_default().push(*b); beside.entry(*b).or_default().push(*a) });
        o.rim = beside.into_iter().filter(|(_, v)| v.len() == 2).map(|(i, v)| (i, [v[0], v[1]])).collect();
        o.rim.sort_unstable();
        // the flat cloth: unrolled round the trunk, and round each leg
        let hip = m.joints[2];
        o.flat = o.tris.iter().map(|t| {
            let p = t.map(|i| rest[i as usize]);
            let mid = (p[0] + p[1] + p[2]) / 3.0;
            let leg = mid.y < m.crotch;
            let (cx, r) = if leg { (hip.x * mid.x.signum(), 0.085) } else { (0.0, 0.145) };
            let turn = |p: Vec3| (p.x - cx).atan2(p.z - hip.z);
            let first = turn(mid);
            p.map(|p| {
                let mut a = turn(p);
                while a - first > std::f32::consts::PI { a -= std::f32::consts::TAU }
                while a - first < -std::f32::consts::PI { a += std::f32::consts::TAU }
                Vec2::new(a * r + if leg { mid.x.signum() * 0.8 } else { 0.0 }, p.y)
            })
        }).collect();
        Ok(o)
    }

    /// Moves the posed skin a little in where cloth covers it, so that it never shows
    /// through. Do this after [`Self::on`].
    pub fn tuck(&self, skin: &mut [Vec3], under: f32) {
        let out = normals(skin, &self.skin_tris);
        for ((p, n), c) in skin.iter_mut().zip(out).zip(&self.cover) {
            *p -= n * (under * smooth(-0.001, 0.011, *c));
        }
    }

    /// Where its points are on the posed `skin` (from [`Person::pose`]).
    #[must_use]
    pub fn on(&self, skin: &[Vec3]) -> Vec<Vec3> {
        let out = normals(skin, &self.skin_tris);
        let mut p: Vec<Vec3> = Vec::with_capacity(self.from.len());
        let mut n: Vec<Vec3> = Vec::with_capacity(self.from.len());
        for ([a, b], s) in &self.from {
            let (i, j) = ((a & !MID) as usize, *b as usize);
            if a & MID != 0 {
                p.push(p[i].lerp(p[j], *s));
                n.push(n[i].lerp(n[j], *s).normalize_or(n[i]));
            } else {
                // rounded, not on the straight line between the two
                let (pi, pj, ni, nj) = (skin[i], skin[j], out[i], out[j]);
                let d = pj - pi;
                p.push(pi.lerp(pj, *s) + (ni * ni.dot(d) - nj * nj.dot(d)) * (0.5 * s * (1.0 - s)));
                n.push(ni.lerp(nj, *s).normalize_or(ni));
            }
        }
        // the scissors and the elastic make a clean line of the hem, along the skin and
        // never into it
        let lie: Vec<Vec3> = self.rim.iter().map(|(i, _)| p[*i as usize]).collect();
        for _ in 0..14 {
            let new: Vec<Vec3> = self.rim.iter().zip(&lie).map(|((i, [a, b]), l)| {
                let q = p[*i as usize] * 0.5 + (p[*a as usize] + p[*b as usize]) * 0.25;
                let n = n[*i as usize];
                q + n * (*l - q).dot(n).max(0.0)
            }).collect();
            self.rim.iter().zip(new).for_each(|((i, _), q)| p[*i as usize] = q);
        }
        let floor = p.clone();
        let mut at: Vec<Vec3> = p.iter().zip(&n).zip(&self.off).map(|((p, n), o)| *p + *n * *o).collect();
        // stretched cloth is as short as it can be, but outside the skin
        for _ in 0..(self.firm * 110.0) as usize {
            let old = at.clone();
            for (i, near) in self.next.iter().enumerate() {
                if near.len() < 4 || self.edge[i] <= 0.0 {
                    continue;
                }
                let mean = near.iter().map(|j| old[*j as usize]).sum::<Vec3>() / near.len() as f32;
                let to = old[i].lerp(mean, 0.6);
                // it slides nowhere: only off the skin or back to it
                let up = (to - floor[i]).dot(n[i]).clamp(self.off[i], self.off[i] + 0.028);
                at[i] = floor[i] + n[i] * up;
            }
        }
        at
    }
}

const MID: u32 = 1 << 31;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Motion, PersonRecipe};

    #[test]
    fn every_cut_covers_what_it_should_in_every_pose() {
        for (p, names) in [(PersonRecipe::man(1, 1.79, 77.0), &["swim trunks", "jammers", "briefs", "leggings"][..]), (PersonRecipe::woman(2, 1.68, 62.0), &["one-piece", "bikini", "sporty bikini", "leggings", "bandeau bikini"][..])] {
            let p = Person::new(&p).unwrap();
            let skin: Vec<Vec3> = p.pose(&Motion::Walk.pose(&p.anatomy, 0.4)).unwrap().iter().map(|p| Vec3::from(*p)).collect();
            for n in names {
                let c = Fitted::cut(&p, &fit(n).unwrap()).unwrap();
                let at = c.on(&skin);
                assert!(c.tris.len() > 1500, "{n}: {}", c.tris.len());
                assert_eq!(c.tris.len(), c.flat.len());
                assert!(at.iter().all(|p| p.is_finite()));
                // no long slivers from one leg or arm to another
                let long = c.tris.iter().flat_map(|t| (0..3).map(|k| at[t[k] as usize].distance(at[t[(k + 1) % 3] as usize]))).fold(0.0, f32::max);
                assert!(long < 0.05, "{n}: side of {long}");
            }
        }
    }

    #[test]
    fn a_full_chest_is_covered_to_its_side() {
        for size in [0.0, 1.5, 3.0] {
            let mut r = PersonRecipe::woman(2, 1.68, 66.0);
            r.body.set(crate::BodyArea::Bust, size);
            let p = Person::new(&r).unwrap();
            let m = measure(&p).unwrap();
            let skin = crate::Dressed::new(&p).unwrap().skin().to_vec();
            let c = Fitted::cut(&p, &fit("one-piece").unwrap()).unwrap();
            let y = m.joints[0];
            let side = skin.iter().zip(&c.cover).filter(|(p, _)| p.x.abs() > 0.115 && p.x.abs() < y.x + 0.02 && p.z > y.z + 0.085 && p.y < y.y - 0.07 && p.y > y.y - 0.20);
            let (least, n) = side.fold((f32::MAX, 0), |(l, n), (_, c)| (l.min(*c), n + 1));
            println!("size {size}: {n} points, least {least}");
            assert!(n == 0 || least > 0.0, "size {size}: bare by {least} m");
        }
    }
}
