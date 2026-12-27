// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One pattern for every garment. A T-shirt, a slip dress, dungarees and a
//! romper are the same outline with other numbers: how the neck is cut, what
//! covers the arms, how close it follows the body, and whether it ends in a
//! hem or in two legs.

use crate::block::{Block, Pattern, Shape, of_sleeve, tailor};
use crate::trousers::Trousers;
use crate::pattern::{Panel, Sewn, sew_all};
use crate::tailor::{Measures, curve, whole};
use bevy_math::Vec2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Line {
    Round,
    Vee,
    Square,
    /// Two curves that meet in a soft point.
    Heart,
}

/// What the garment hangs from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Top {
    /// Over the shoulders. Half the width of the neck hole, and how far it goes
    /// down in front and behind, metres.
    Neck { line: Line, wide: f32, front: f32, back: f32 },
    /// Straight round the chest, `high` metres over the fullest part, held up by elastic.
    Tube { high: f32 },
    /// From the waist, or `rise` metres over it.
    Waist { rise: f32 },
    /// Dungarees: a bib in front, and behind up to where the straps cross.
    Bib { wide: f32, high: f32, back: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arms {
    /// `long`: 0 cap, 0.35 T-shirt, 0.6 elbow, 1 wrist. `wide`: cloth to spare round the arm, metres.
    Sleeve { long: f32, wide: f32 },
    /// Bare, on straps this wide.
    Strap(f32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lower {
    /// `to` as in [`Design::level`]; extra width at the hem, all round, metres.
    Hem { to: f32, flare: f32 },
    /// Two legs to `to`; how close they follow the leg, 0 straight to 1 skin tight;
    /// cloth to spare round the thigh; extra round the hem.
    Legs { to: f32, close: f32, ease: f32, flare: f32 },
}

/// Where elastic draws the cloth together, and to what share.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Elastic {
    /// This much of its length, or 0 for none.
    pub waist: f32,
    pub hem: f32,
    pub cuff: f32,
    pub neck: f32,
    /// How deep the bands at hem and cuff are, metres.
    pub deep: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Design {
    pub top: Top,
    pub arms: Arms,
    /// 0 hangs straight from the widest part, 1 follows the body.
    pub fit: f32,
    /// Cloth to spare round the body, metres; less than 0 stretches.
    pub ease: f32,
    pub lower: Lower,
    pub elastic: Elastic,
    /// Worn open in front by this much, metres; 0 closed.
    pub open: f32,
    /// Side of the triangles, metres.
    pub edge: f32,
    /// Cut from real pieces with set-in sleeves; `fit` and `ease` then only say how it is
    /// hung on the wearer before it is drawn in. Needs [`Top::Neck`], [`Arms::Sleeve`],
    /// [`Lower::Hem`] and a closed front.
    pub block: Option<Block>,
    /// The same for trousers; needs [`Top::Waist`] and [`Lower::Legs`].
    pub trousers: Option<Trousers>,
}

impl Default for Design {
    /// A plain T-shirt.
    fn default() -> Self {
        Self {
            top: Top::Neck { line: Line::Round, wide: 0.090, front: 0.092, back: 0.018 },
            arms: Arms::Sleeve { long: 0.35, wide: 0.05 },
            fit: 0.25,
            ease: 0.12,
            lower: Lower::Hem { to: 0.85, flare: 0.0 },
            elastic: Elastic::default(),
            open: 0.0,
            edge: 0.012,
            block: None,
            trousers: None,
        }
    }
}

impl Design {
    /// How high above the floor: -1 the chest, 0 the waist, 1 the crotch, 2 the knee, 3 the ankle, anything between.
    #[must_use]
    pub fn level(m: &Measures, to: f32) -> f32 {
        let [shoulder, _, _, knee, ankle] = m.joints;
        let at = [shoulder.y - 0.13, m.waist, m.crotch, knee.y, ankle.y + 0.02];
        let k = (to + 1.0).clamp(0.0, 3.999);
        let i = k as usize;
        at[i] + (at[i + 1] - at[i]) * (k - i as f32)
    }

    /// The pieces it is cut from, when it has a [`Block`] or [`Trousers`].
    #[must_use]
    pub fn pattern(&self, m: &Measures) -> Option<Pattern> {
        if let (Some(t), Top::Waist { rise }, Lower::Legs { to, .. }) = (self.trousers, self.top, self.lower) {
            let m = &m.for_trousers();
            return Some(t.draw(m, m.waist - 0.03 + rise, Self::level(m, to)));
        }
        let (Some(block), Top::Neck { wide, front, back, .. }, Arms::Sleeve { long, .. }, Lower::Hem { to, .. }) = (self.block, self.top, self.arms, self.lower) else { return None };
        let [shoulder, elbow, ..] = m.joints;
        let far = 0.12 + 1.9 * long;
        Some(block.draw(m, &Shape { neck: [wide, front, back], sleeve: elbow.distance(shoulder) * far + 0.02, far, hem: Self::level(m, to) }))
    }

    /// Cuts and sews it for a person.
    #[must_use]
    pub fn cut(&self, m: &Measures) -> Sewn {
        let own;
        let m = if self.trousers.is_some() { own = m.for_trousers(); &own } else { m };
        let [shoulder, elbow, hip, knee, _] = m.joints;
        let chest = shoulder.y - 0.12;
        let bust = (0..12).map(|k| m.girth(chest + 0.01 - 0.013 * k as f32)).fold(0.0, f32::max);
        let widest = (0..8).map(|k| m.girth(hip.y + 0.06 - 0.02 * k as f32)).fold(0.0, f32::max);
        let hem = match self.lower {
            Lower::Hem { to, .. } | Lower::Legs { to, .. } => Self::level(m, to),
        };
        let spare = self.ease / 4.0;
        // Half the width of a panel at a height, down to the hips.
        let boxy = if hem < hip.y + 0.05 { bust.max(widest) } else { bust };
        let side = |y: f32| {
            let body = m.girth(y.max(hip.y - 0.02));
            (boxy + (body - boxy) * self.fit) / 4.0 + spare
        };
        // From `y` down to the end, and what comes at the bottom.
        let down = |y: f32| -> Vec<(bool, Vec<Vec2>)> {
            let mut out = Vec::new();
            let stop = match self.lower {
                Lower::Hem { .. } => hem.max(hip.y - 0.02),
                Lower::Legs { .. } => hip.y - 0.02,
            };
            let n = (((y - stop) / 0.035).ceil().max(1.0)) as usize;
            out.push((false, (0..n).map(|k| { let h = y + (stop - y) * k as f32 / n as f32; Vec2::new(side(h), h) }).collect()));
            match self.lower {
                Lower::Hem { flare, .. } if hem >= hip.y - 0.02 => out.push((true, vec![Vec2::new(side(hem) + flare / 4.0, hem), Vec2::new(0.0, hem)])),
                Lower::Hem { flare, .. } => {
                    let seat = side(stop);
                    out.push((false, vec![Vec2::new(seat, stop)]));
                    let slope = flare / 4.0 / (stop - hem);
                    if slope > 0.02 {
                        // a slice of a ring, so that the hem hangs level
                        let apex = Vec2::new(0.0, stop + seat / slope);
                        let round = apex.y - hem;
                        out.push((true, (0..=16).rev().map(|k| { let (x, y) = (slope.atan() * k as f32 / 16.0).sin_cos(); apex + Vec2::new(x, -y) * round }).collect()));
                    } else {
                        out.push((true, vec![Vec2::new(seat + flare / 4.0, hem), Vec2::new(0.0, hem)]));
                    }
                }
                Lower::Legs { close, ease, flare, .. } => {
                    // down under the seat and up again takes cloth that a flat leg lacks
                    let stretch = (-self.ease * 1.2).clamp(0.0, 0.05);
                    let fork = Vec2::new(0.0, m.crotch - if hem > knee.y { 0.030 } else { 0.055 } * (1.0 - close) - 0.012 + stretch);
                    let first = fork.y - 0.045;
                    let thigh = m.leg(m.crotch - 0.05) / 2.0;
                    let seat = side(stop);
                    let long = (fork.y - hem).max(0.01);
                    let to_calf = (fork.y - knee.y + 0.09).max(0.05);
                    let calf = (0..8).map(|k| m.leg(knee.y - 0.05 - 0.02 * k as f32)).fold(0.0, f32::max) / 2.0;
                    let half = |y: f32| {
                        let t = ((fork.y - y) / (fork.y - hem).max(0.01)).clamp(0.0, 1.0);
                        // straight to the calf, and straight on: a seam that went in at the knee and
                        // out again would stand off the leg in points
                        let own = thigh + (calf - thigh) * (t * long / to_calf).min(1.0);
                        (thigh + (own - thigh) * close + ease / 2.0 * (1.0 - 0.35 * close * t) + flare / 2.0 * t * t) / 2.0
                    };
                    let mid = |y: f32| (m.shank(y.min(m.crotch - 0.05))).max(half(y) + 0.010f32.max(0.6 * self.edge));
                    let steps = (((first - hem) / 0.07).ceil().max(1.0)) as usize;
                    let at = |k: usize| first + (hem - first) * k as f32 / steps as f32;
                    let outer = |y: f32| { let x = mid(y) + half(y); let t = ((stop - y) / 0.32).clamp(0.0, 1.0); seat.max(x) + (x - seat.max(x)) * t * t * (3.0 - 2.0 * t) };
                    out.push((false, std::iter::once(Vec2::new(seat, stop)).chain((0..steps).map(|k| Vec2::new(outer(at(k)), at(k)))).collect()));
                    out.push((true, vec![Vec2::new(outer(hem), hem)]));
                    // cloth goes under the seat, so short legs would hang higher inside than outside
                    let drop = if hem > knee.y { 0.03 } else { 0.0 };
                    out.push((false, (1..=steps).rev().map(|k| Vec2::new((mid(at(k)) - half(at(k))).max(0.010), at(k) - drop * k as f32 / steps as f32)).collect()));
                    out.push((false, vec![Vec2::new(0.016, first + 0.018), fork]));
                }
            }
            out
        };

        let mut arm = None;
        let mut cuffs = None;
        let band = match self.top {
            Top::Waist { rise } => m.waist - 0.03 + rise,
            _ => m.waist,
        };
        let piece = |front: bool, arm: &mut Option<[Vec2; 3]>, cuffs: &mut Option<[Vec2; 2]>| -> Vec<(bool, Vec<Vec2>)> {
            let mut left: Vec<(bool, Vec<Vec2>)> = Vec::new();
            match self.top {
                Top::Waist { .. } => {
                    left.push((true, vec![Vec2::new(0.0, band - if front { 0.012 } else { 0.0 })]));
                    // drawn in to the waist, whatever the hips are
                    let x = (m.girth(band) / 4.0 + 0.010).min(side(band));
                    left.push((false, vec![Vec2::new(x, band)]));
                    left.extend(down((band + hip.y) * 0.5));
                }
                Top::Tube { high } => {
                    let y = chest + high;
                    left.push((true, vec![Vec2::new(0.0, y + if front { 0.006 } else { -0.012 })]));
                    left.extend(down(y));
                }
                Top::Bib { wide, high, back } => {
                    let y = m.waist + if front { high } else { back };
                    let w = if front { wide } else { wide * 0.42 };
                    let at = Vec2::new(side(m.waist) , m.waist + 0.01);
                    left.push((true, vec![Vec2::new(0.0, y), Vec2::new(w, y)]));
                    left.push((true, curve(Vec2::new(w + 0.004, y - 0.02), Vec2::new(w + 0.012, m.waist + 0.08), Vec2::new(w + 0.05, m.waist + 0.03), at)));
                    left.extend(down(at.y));
                }
                Top::Neck { line, wide, front: f, back: b } => {
                    let up = 0.012;
                    let drop = if front { f } else { b };
                    let neck = Vec2::new(wide, m.top(wide) + up);
                    let dip = Vec2::new(0.0, neck.y - drop);
                    let line = if front || b > 0.08 { line } else { Line::Round };
                    left.push((true, match line {
                        Line::Round => curve(dip, dip + Vec2::X * wide * 0.75, neck - Vec2::new(0.004, drop * 0.55), neck),
                        Line::Vee => (0..8).map(|k| { let t = k as f32 / 8.0; dip.lerp(neck, t) + Vec2::new(0.10 * wide, -0.03 * drop) * (t * (1.0 - t) * 4.0) }).collect(),
                        Line::Square => vec![dip, Vec2::new(wide * 0.94, dip.y + 0.006)],
                        Line::Heart => curve(dip - Vec2::Y * 0.022, dip + Vec2::new(wide * 0.30, 0.035), Vec2::new(wide * 0.95, dip.y + 0.045), Vec2::new(wide * 0.98, dip.y + 0.052)),
                    }));
                    let pit_y = |half: f32, q: Vec2, along: Vec2| (q.y + along.y / along.x * (half - q.x)).min(chest + 0.03);
                    match self.arms {
                        Arms::Sleeve { long, wide: w } => {
                            let along = (elbow - shoulder).truncate().normalize_or(Vec2::X);
                            let under_way = -along.perp();
                            // a real sleeve gets its length from its piece
                            let far = 0.12 + 1.9 * if self.block.is_some() { long.max(0.35) } else { long };
                            let over = m.arm(0.55) / 2.0;
                            let point = shoulder.truncate() - under_way * (over * 0.62 + up);
                            let tip = point + along * (elbow.distance(shoulder) * far);
                            let cuff = m.arm(far.min(1.72)) / 2.0 + 0.012 + w * 0.5;
                            let q = point + under_way * (over + 0.030 + w * 0.5);
                            let half = side(chest);
                            let pit = Vec2::new(half, pit_y(half, q, along));
                            // On a broad chest with short arms the side would lie further out than the
                            // sleeve ends, and leave the armpit bare. So a short sleeve goes on to the
                            // elbow if it must, and the side comes in for what is still missing.
                            let short = (0.02 * (long / 0.35).min(1.0) - (tip + under_way * cuff - pit).dot(along)).max(0.0);
                            let longer = short.min(elbow.distance(shoulder) * (1.0 - far).max(0.0));
                            let tip = tip + along * longer;
                            let pit = pit - along * (short - longer);
                            let under = tip + under_way * cuff;
                            left.push((false, vec![neck, point]));
                            left.push((true, vec![tip]));
                            left.push((false, vec![under]));
                            left.push((false, curve(under.lerp(pit, 0.82), pit, pit, pit - Vec2::Y * 0.05)));
                            left.extend(down(pit.y - 0.05));
                            *arm = Some([point, pit, along]);
                            *cuffs = Some([tip, along]);
                        }
                        Arms::Strap(w) => {
                            let b = Vec2::new(wide + w, m.top(wide + w) + up);
                            // what is worn over a shirt leaves its sleeves room
                            let pit = Vec2::new(side(chest + 0.02), chest + 0.03 - 0.4 * (self.ease - 0.10).max(0.0));
                            left.push((false, vec![neck]));
                            left.push((true, curve(b, b - Vec2::Y * 0.10, pit - Vec2::X * 0.045, pit)));
                            left.push((false, vec![pit]));
                            left.extend(down(pit.y - 0.03));
                        }
                    }
                }
            }
            left
        };
        let front = piece(true, &mut arm, &mut cuffs);
        let back = whole(&piece(false, &mut arm, &mut cuffs));
        let fronts = if self.open > 0.0 { parted(&front, self.open / 2.0) } else { vec![whole(&front)] };
        let deep = if matches!(self.lower, Lower::Legs { .. }) { 0.85 } else { 0.75 };
        let mut s = sew_all(&fronts, &back, self.edge, deep, &|p| m.middle(p));
        s.arm = arm;
        if let Lower::Hem { flare, .. } = self.lower {
            let stop = hem.max(hip.y - 0.02);
            let (seat, long) = (side(stop), stop - hem);
            let slope = flare / 4.0 / long.max(0.01);
            if slope > 0.12 {
                // A full skirt is a slice of a ring at the top as well as at the hem, or
                // all its width would hang in two corners at the sides.
                let (apex, wide) = (Vec2::new(0.0, stop + seat / slope), slope.atan());
                let (r0, r1, round) = (seat / slope, seat / wide, seat / slope + long);
                s.rest = s.flat.iter().map(|q| {
                    if (q[0].y + q[1].y + q[2].y) / 3.0 > stop {
                        return *q;
                    }
                    q.map(|p| {
                        let d = p - apex;
                        let turn = d.x.atan2(-d.y);
                        let top = r0 / turn.cos();
                        let far = r1 + long * (d.length() - top) / (round - top).max(0.01);
                        let (x, y) = turn.sin_cos();
                        Vec2::new(x, -y) * far
                    })
                }).collect();
            }
        }
        if let Lower::Legs { .. } = self.lower {
            // Flat on the table two legs lie side by side and push the thighs outwards; as cut
            // the seam at the side runs straight, and the leg reaches in under the seat instead.
            // Otherwise it stands off the thigh in a corner.
            let outline: Vec<Vec2> = front.iter().flat_map(|(_, p)| p.iter().copied()).collect();
            let out = |y: f32| outline.windows(2).filter(|w| (w[0].y - y) * (w[1].y - y) <= 0.0 && w[0].y != w[1].y)
                .map(|w| w[0].x + (w[1].x - w[0].x) * (y - w[0].y) / (w[1].y - w[0].y)).fold(0.0, f32::max);
            let stop = hip.y - 0.02;
            let fork = m.crotch - 0.03;
            let (seat, end) = (side(stop), out(hem + 0.001));
            // how far a spot of the left half moves in: above the fork less the nearer to the middle
            let inward = |x: f32, y: f32| {
                let wide = out(y.clamp(hem + 0.001, stop));
                let down = ((stop - y) / (stop - hem).max(0.01)).clamp(0.0, 1.0);
                let too_far = (wide - seat - (end - seat) * down).max(0.0);
                let t = ((fork - y) / 0.08).clamp(0.0, 1.0);
                let share = (x / wide).clamp(0.0, 1.0);
                too_far * (share + (1.0 - share) * t * t * (3.0 - 2.0 * t))
            };
            s.rest = s.flat.iter().map(|q| {
                let left = (q[0].x + q[1].x + q[2].x).signum();
                q.map(|p| if p.y < stop {
                    Vec2::new(p.x - left * inward(p.x * left, p.y), p.y)
                } else { p })
            }).collect();
        }
        let pattern = if self.open > 0.0 { None } else { self.pattern(m) };
        if let Some(p) = &pattern {
            let plain = s.clone();
            if tailor(&mut s, p, self.edge) != Some(0) {
                s = plain; // better the old cut than a torn one
            }
        }
        self.draw_in(&mut s, m, [hem, band], cuffs);
        if self.block.is_some() && pattern.is_some() && !s.snug.is_empty() && !s.rest.is_empty() {
            // a sleeve lies upright on its piece
            let sleeve = of_sleeve(&s);
            s.snug.iter_mut().zip(sleeve).filter(|x| x.1).for_each(|(x, _)| x.0 = Vec2::X);
        }
        s
    }

    fn draw_in(&self, s: &mut Sewn, m: &Measures, [hem, band]: [f32; 2], cuffs: Option<[Vec2; 2]>) {
        let e = self.elastic;
        if e == Elastic::default() && !matches!(self.top, Top::Tube { .. }) {
            return;
        }
        s.snug = s.tris.iter().zip(&s.flat).map(|(t, q)| {
            let p = (q[0] + q[1] + q[2]) / 3.0;
            let a = Vec2::new(p.x.abs(), p.y);
            let far = t.iter().map(|i| s.edge[*i as usize][0]).sum::<f32>() / 3.0;
            if let Some([tip, along]) = cuffs && e.cuff > 0.0 && (tip - a).dot(along) < e.deep && a.distance(tip) < 0.30 {
                let across = along.perp();
                return (Vec2::new(across.x * p.x.signum(), across.y), e.cuff);
            }
            if e.hem > 0.0 && p.y < hem + e.deep {
                return (Vec2::X, e.hem);
            }
            let waist = matches!(self.top, Top::Waist { .. });
            if e.waist > 0.0 && if waist { p.y > band - 0.035 } else { (p.y - m.waist).abs() < 0.018 } {
                return (Vec2::X, e.waist);
            }
            if matches!(self.top, Top::Tube { .. }) && p.y > m.waist && far < 0.022 {
                return (Vec2::X, 0.90);
            }
            if e.neck > 0.0 && matches!(self.top, Top::Neck { .. }) && far < 0.022 && p.y > m.waist {
                return (Vec2::X, e.neck);
            }
            (Vec2::X, 1.0)
        }).collect();
    }
}

/// Both halves of a front that stands open by twice `gap`.
fn parted(left: &[(bool, Vec<Vec2>)], gap: f32) -> Vec<Panel> {
    let mut p = Panel::default();
    for (open, points) in left {
        let kept: Vec<Vec2> = points.iter().map(|q| Vec2::new(q.x.max(gap), q.y)).collect();
        p.go(*open, &kept);
    }
    // points that fell together
    let mut o = Panel::default();
    for (q, open) in p.outline.iter().zip(&p.open) {
        if o.outline.last().is_none_or(|l| l.distance(*q) > 0.002) {
            o.go(*open, &[*q]);
        } else if let Some(last) = o.open.last_mut() {
            *last = *open; // what goes on from here is the later one's
        }
    }
    if let Some(last) = o.open.last_mut() {
        *last = true;
    }
    let right = Panel { outline: o.outline.iter().map(|q| Vec2::new(-q.x, q.y)).collect(), open: o.open.clone() };
    vec![o, right]
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    /// A person of tubes: enough to cut by.
    fn tubes() -> Measures {
        let mut skin = Vec::new();
        let mut ring = |c: Vec3, r: Vec2, way: Vec3| {
            let a = way.cross(Vec3::Z).normalize_or(Vec3::X);
            (0..40).for_each(|k| { let (s, o) = (k as f32 / 40.0 * std::f32::consts::TAU).sin_cos(); skin.push(c + a * (r.x * o) + Vec3::Z * (r.y * s)); });
        };
        for k in 0..80 {
            let y = 0.84 + k as f32 * 0.0085;
            let waist = (-((y - 1.10) / 0.10f32).powi(2)).exp();
            let neck = ((y - 1.42) / 0.06).clamp(0.0, 1.0);
            ring(Vec3::Y * y, Vec2::new(0.165 - 0.030 * waist - 0.105 * neck, 0.115 - 0.02 * waist - 0.05 * neck), Vec3::Y);
        }
        for side in [-1.0, 1.0] {
            for k in 0..100 {
                let y = 0.06 + k as f32 * 0.0079;
                ring(Vec3::new(side * 0.095, y, 0.0), Vec2::splat(0.045 + 0.035 * y / 0.84), Vec3::Y);
            }
            for k in 0..60 {
                let t = k as f32 / 59.0;
                ring(Vec3::new(side * (0.17 + 0.50 * t), 1.40 - 0.30 * t, 0.0), Vec2::splat(0.050 - 0.022 * t), Vec3::new(side * 0.5, -0.3, 0.0));
            }
        }
        Measures::new(skin, [Vec3::new(0.17, 1.40, 0.0), Vec3::new(0.40, 1.262, 0.0), Vec3::new(0.095, 0.90, 0.0), Vec3::new(0.095, 0.47, 0.0), Vec3::new(0.095, 0.08, 0.0)])
    }

    #[test]
    fn every_kind_is_one_sound_piece_of_cloth() {
        let m = tubes();
        let neck = |line, front, back| Top::Neck { line, wide: 0.09, front, back };
        let legs = |to, close| Lower::Legs { to, close, ease: 0.05, flare: 0.0 };
        let hem = |to, flare| Lower::Hem { to, flare };
        let bare = Arms::Strap(0.04);
        let all = [
            Design::default(),
            Design { top: neck(Line::Vee, 0.16, 0.02), arms: Arms::Sleeve { long: 1.0, wide: 0.08 }, open: 0.03, ..Design::default() },
            Design { top: neck(Line::Square, 0.12, 0.10), arms: bare, fit: 0.9, lower: hem(1.6, 0.5), ..Design::default() },
            Design { top: neck(Line::Heart, 0.12, 0.10), arms: bare, lower: legs(1.3, 0.2), ..Design::default() },
            Design { top: Top::Tube { high: 0.05 }, lower: hem(-0.2, 0.0), fit: 1.0, ease: -0.05, ..Design::default() },
            Design { top: Top::Waist { rise: 0.0 }, lower: legs(3.0, 0.9), fit: 1.0, ..Design::default() },
            Design { top: Top::Waist { rise: 0.02 }, lower: hem(1.5, 0.9), ..Design::default() },
            Design { top: Top::Bib { wide: 0.12, high: 0.20, back: 0.12 }, lower: legs(3.0, 0.2), ..Design::default() },
        ];
        for d in all {
            let s = d.cut(&m);
            assert!(s.tris.len() > 600, "{d:?}: {}", s.tris.len());
            assert!(s.at.iter().all(|p| p.is_finite()), "{d:?}");
            // no edge belongs to three triangles, and all hangs together
            let mut n = std::collections::HashMap::new();
            let mut root: Vec<u32> = (0..s.at.len() as u32).collect();
            fn find(r: &mut [u32], mut i: u32) -> u32 { while r[i as usize] != i { r[i as usize] = r[r[i as usize] as usize]; i = r[i as usize]; } i }
            for t in &s.tris {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    *n.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
                    let (a, b) = (find(&mut root, a), find(&mut root, b));
                    root[a as usize] = b;
                }
            }
            assert!(n.values().all(|k| *k < 3), "{d:?}");
            assert_eq!(s.holes(), 0, "{d:?}");
            let used: std::collections::HashSet<u32> = s.tris.iter().flatten().copied().collect::<Vec<_>>().into_iter().map(|i| find(&mut root, i)).collect();
            assert_eq!(used.len(), 1, "{d:?} falls apart");
        }
        // Coarse cloth too: once the gap between the legs fell between two of its points.
        for edge in (12..=36).step_by(2) {
            for close in [0.0, 0.6, 0.7, 0.8, 0.95] {
                for to in [1.3, 2.98] {
                    let d = Design { top: Top::Waist { rise: -0.02 }, lower: legs(to, close), fit: 0.85, edge: edge as f32 * 0.001, ..Design::default() };
                    assert_eq!(d.cut(&m).holes(), 0, "{d:?}");
                }
            }
        }
    }
}
