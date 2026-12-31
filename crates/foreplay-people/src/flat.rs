// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A garment on the cutting table: its flat pieces for one person, and the places on their edges
//! to take hold of. Whoever drags a [`Handle`] turns a dial of the cut ([`Own::set`]), so what is
//! drawn on the table is always what is sewn and worn.

use bevy_math::Vec2;
use foreplay_drape::{Edge, Measures, Pattern};

use crate::tailored::{Finished, Own};
use crate::wardrobe::Dressed;

/// A place on the edge of a piece that a dial moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handle {
    /// Which of [`Pattern::pieces`].
    pub piece: usize,
    pub dial: &'static str,
    pub at: Vec2,
    /// Where it is with the dial at -1, -0.5, 0, 0.5 and 1: many a dial stops short, as a hem does
    /// at the floor.
    pub way: [Vec2; 5],
}

impl Handle {
    /// The dial for somebody who drags it to `p`.
    #[must_use]
    pub fn turned(&self, p: Vec2) -> f32 {
        let along = |k: usize| {
            let (a, b) = (self.way[k], self.way[k + 1]);
            let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-9)).clamp(0.0, 1.0);
            (a.lerp(b, t).distance(p), (k as f32 + t) * 0.5 - 1.0)
        };
        // where the way stands still, the least turn that gets there
        let near = |a: &(f32, f32), b: &(f32, f32)| if (a.0 - b.0).abs() < 1e-5 { a.1.abs().total_cmp(&b.1.abs()) } else { a.0.total_cmp(&b.0) };
        let v = (0..4).map(along).min_by(near).map_or(0.0, |x| x.1);
        if v.abs() < 0.03 { 0.0 } else { v }
    }
}

/// The pieces of one garment for one person.
#[derive(Clone, Debug, Default)]
pub struct Flat {
    pub pattern: Pattern,
    pub handles: Vec<Handle>,
}

/// Where on a piece.
#[derive(Clone, Copy, Debug)]
enum Spot {
    Start(Edge),
    Middle(Edge),
    End(Edge),
    /// On the edge at this height.
    Level(Edge, f32),
}

impl Spot {
    fn on(self, p: &Pattern, piece: usize) -> Option<Vec2> {
        let (Self::Start(e) | Self::Middle(e) | Self::End(e) | Self::Level(e, _)) = self;
        let line = p.pieces.get(piece)?.edge(e);
        match self {
            Self::Start(_) => line.first().copied(),
            Self::End(_) => line.last().copied(),
            Self::Middle(_) => Some(line.first()?.lerp(*line.last()?, 0.5)),
            // from below: over the side of a loose shirt lies its sleeve
            Self::Level(_, y) => line.windows(2).rev().find(|w| (w[0].y - y) * (w[1].y - y) <= 0.0 && w[0].y != w[1].y)
                .map(|w| w[0].lerp(w[1], (y - w[0].y) / (w[1].y - w[0].y))),
        }
    }
}

/// Every place there may be: which piece, the dial, where.
fn spots(p: &Pattern, m: &Measures) -> Vec<(usize, &'static str, Spot)> {
    use Spot::{End, Level, Middle, Start};
    let [shoulder, _, _, knee, _] = m.joints;
    let mut all = Vec::new();
    for (n, piece) in p.pieces.iter().enumerate() {
        let has = |e| !piece.edge(e).is_empty();
        let mut put = |dial, at| all.push((n, dial, at));
        if piece.name.starts_with("sleeve") {
            put("sleeve_room", Start(Edge::Side));
            put("wrist", End(Edge::Side));
            put("sleeves", End(Edge::Hem));
        } else if has(Edge::Rise) {
            put("rise", Middle(Edge::Waist));
            put("shape", Start(Edge::Side));
            put("seat", Level(Edge::Side, m.crotch + 0.09));
            put("legs", Level(Edge::Side, m.crotch - 0.09));
            put("knee", Level(Edge::Side, knee.y));
            put("swing", End(Edge::Side));
            put("length", Middle(Edge::Hem));
        } else {
            put(if n == 0 { "neck" } else { "back" }, Start(Edge::Neck));
            put("neck_width", End(Edge::Neck));
            put("straps", End(Edge::Shoulder));
            put("sleeves", Middle(Edge::Cuff));
            put("sleeve_room", End(Edge::Cuff));
            put("chest", Start(Edge::Side));
            put("rise", Start(Edge::Waist));
            put("room", Level(Edge::Side, if has(Edge::Waist) { m.joints[2].y } else { shoulder.y - 0.22 }));
            put("shape", Level(Edge::Side, m.waist));
            put("legs", Level(Edge::Side, knee.y));
            put("hips", End(Edge::Side));
            put("swing", End(Edge::Side));
            put("length", if has(Edge::Inseam) { Middle(Edge::Hem) } else { End(Edge::Hem) });
        }
    }
    all
}

impl Flat {
    /// `None` for shoes and for what is cut from the skin.
    #[must_use]
    pub fn of(own: &Own, on: &Dressed) -> Option<Self> {
        let m = on.measures();
        let draw = |own: &Own| match own.finished() {
            Finished::Sewn(g) => Some(on.as_worn(&g.design).pieces(m)),
            _ => None,
        };
        let pattern = draw(own)?;
        let of = |dial: &'static str| -> Vec<Handle> {
            let mine: Vec<_> = spots(&pattern, m).into_iter().filter(|s| s.1 == dial).collect();
            if mine.is_empty() {
                return Vec::new();
            }
            let at = [-1.0, -0.5, 0.0, 0.5, 1.0].map(|v| {
                let mut o = own.clone();
                o.set(dial, v);
                draw(&o).unwrap_or_default()
            });
            mine.into_iter().filter_map(|(piece, dial, spot)| {
                let now = spot.on(&pattern, piece)?;
                let way = [0, 1, 2, 3, 4].map(|k| spot.on(&at[k], piece));
                let [Some(a), Some(b), Some(c), Some(d), Some(e)] = way else { return None };
                let way = [a, b, c, d, e];
                // what hardly moves cannot be dragged
                way.iter().any(|q| q.distance(c) > 0.002).then_some(Handle { piece, dial, at: now, way })
            }).collect()
        };
        let handles = std::thread::scope(|s| {
            let all: Vec<_> = own.dials().map(|d| s.spawn(|| of(d.name))).collect();
            all.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        });
        Some(Self { pattern, handles })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::closet::CLOSET;
    use crate::{Person, PersonRecipe};

    #[test]
    fn a_dragged_edge_follows_the_hand() {
        let person = Person::new(&PersonRecipe { sex: 1.0, ..PersonRecipe::default() }).unwrap();
        let on = Dressed::new(&person).unwrap();
        for (name, least) in [("fitted dress shirt", 9), ("fitted t-shirt", 9), ("slim jeans", 6), ("t-shirt", 6), ("jeans", 4)] {
            let own = Own::new(name).unwrap();
            let f = Flat::of(&own, &on).unwrap();
            let mut dials: Vec<_> = f.handles.iter().map(|h| h.dial).collect();
            dials.sort_unstable();
            dials.dedup();
            assert!(dials.len() >= least, "{name}: {dials:?}");
            for h in &f.handles {
                assert!(h.at.distance(h.way[2]) < 1e-4, "{name} {}", h.dial);
                let v = if h.way[3].distance(h.way[2]) > 0.004 { 0.5 } else { -0.5 };
                let to = h.way[if v > 0.0 { 3 } else { 1 }];
                let turned = h.turned(to);
                assert!((turned - v).abs() < 0.01, "{name} {}: {turned}", h.dial);
                let mut o = own.clone();
                o.set(h.dial, turned);
                let now = Flat::of(&o, &on).unwrap();
                let now = now.handles.iter().find(|x| (x.piece, x.dial) == (h.piece, h.dial)).unwrap();
                assert!(now.at.distance(to) < 0.012, "{name} {}: {} away", h.dial, now.at.distance(to));
            }
        }
    }

    #[test]
    fn everything_sewn_lies_on_the_table() {
        let on = Dressed::new(&Person::new(&PersonRecipe::default()).unwrap()).unwrap();
        for g in &CLOSET {
            let f = Flat::of(&Own::new(g.name).unwrap(), &on).unwrap();
            assert!(f.pattern.pieces.len() >= 2 && f.handles.len() >= 4, "{}: {} handles", g.name, f.handles.len());
        }
    }
}
