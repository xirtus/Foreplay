// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A garment on the cutting table: its flat pieces for one person, and the places on their edges
//! to take hold of. Whoever drags a [`Handle`] turns a dial of the cut ([`Own::set`]), so what is
//! drawn on the table is always what is sewn and worn.

use bevy_math::Vec2;
use foreplay_drape::{Edge, Measures, Pattern, Piece, Top};

use crate::closet::{Garment, Trim};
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
    /// What is sewn on: collars, waistbands, pockets.
    pub small: Vec<Small>,
}

/// A small piece, whole, as large as it is when it is sewn on.
#[derive(Clone, Debug, PartialEq)]
pub struct Small {
    pub name: &'static str,
    /// How many are cut.
    pub count: usize,
    pub outline: Vec<Vec2>,
}

impl Flat {
    /// The whole drawing, to print or to open elsewhere.
    #[must_use]
    pub fn svg(&self) -> String {
        let mut all = self.pattern.clone();
        // as many of each as are cut
        all.pieces.extend(self.small.iter().flat_map(|s| std::iter::repeat_n(s, s.count)).map(|s| {
            let round = s.outline.iter().chain(s.outline.first()).copied().collect();
            Piece { name: s.name, edges: vec![(Edge::Hem, round)], darts: vec![] }
        }));
        all.svg()
    }
}

/// What is sewn on a garment whose large pieces are `p`; the sizes are those of `Garment::finish`.
fn small(g: &Garment, p: &Pattern) -> Vec<Small> {
    let rect = |w: f32, h: f32| vec![Vec2::ZERO, Vec2::new(w, 0.0), Vec2::new(w, -h), Vec2::new(0.0, -h)];
    let pocket = |w: f32| [[0.0, 0.0], [1.0, 0.0], [0.97, -0.95], [0.5, -1.18], [0.03, -0.95]].map(|q| Vec2::from(q) * w).to_vec();
    // both halves of front and back
    let round = |e: Edge| 2.0 * p.pieces.iter().take(2).map(|x| x.long(e)).sum::<f32>();
    let (neck, waist) = (round(Edge::Neck), round(Edge::Waist));
    let cut = g.design.trousers.is_some();
    let mut all = Vec::new();
    let mut put = |name, count, outline: Vec<Vec2>| all.push(Small { name, count, outline });
    for t in g.trims {
        match *t {
            Trim::Neckband(high) if neck > 0.0 => put("neckband, folded", 1, rect(neck, high * 2.0)),
            Trim::Collar(stand, fall, point) if neck > 0.0 => {
                let (l, r) = (-0.35 * point, neck + 0.35 * point);
                put("collar", 2, vec![Vec2::ZERO, Vec2::new(neck, 0.0), Vec2::new(r, -fall - point), Vec2::new(neck * 0.80, -fall), Vec2::new(neck * 0.20, -fall), Vec2::new(l, -fall - point)]);
                put("collar stand", 2, rect(neck, stand));
            }
            Trim::Jeans | Trim::Dress => {
                if cut && waist > 0.0 {
                    put("waistband, half", 2, rect(waist * 0.5 + 0.018, 0.038));
                    put("fly", 2, [[0.0, 0.0], [0.040, 0.0], [0.040, -0.125], [0.032, -0.155], [0.0, -0.165]].map(Vec2::from).to_vec());
                    put("belt loop", 5, rect(0.011, 0.047));
                }
                if *t == Trim::Jeans {
                    put("back pocket", 2, pocket(if cut { 0.125 } else { 0.135 }));
                }
            }
            Trim::ChestPocket(size, _) => {
                let one = g.cloth != "denim" || matches!(g.design.top, Top::Bib { .. });
                put("chest pocket", if one { 1 } else { 2 }, pocket(size));
            }
            // one on each side of the zip
            Trim::Muff if g.trims.contains(&Trim::Zip) => put("front pocket", 2, [[0.0, 0.0], [0.161, 0.0], [0.161, 0.075], [0.091, 0.205], [0.0, 0.205]].map(Vec2::from).to_vec()),
            Trim::Muff => put("front pocket", 1, [[0.0, 0.0], [0.35, 0.0], [0.35, 0.075], [0.28, 0.205], [0.07, 0.205], [0.0, 0.075]].map(Vec2::from).to_vec()),
            Trim::SidePockets => put("pocket flap", 2, rect(0.144, 0.052)),
            Trim::Cargo => {
                put("thigh pocket", 4, rect(0.132, 0.190));
                put("pocket flap", 4, rect(0.138, 0.054));
            }
            _ => {}
        }
    }
    all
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
        let small = match own.finished() {
            Finished::Sewn(g) => small(&g, &pattern),
            _ => Vec::new(),
        };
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
        Some(Self { pattern, handles, small })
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
            assert_eq!(f.small.iter().any(|s| s.name == "collar stand"), name == "fitted dress shirt");
            assert_eq!(f.small.iter().any(|s| s.name == "waistband, half"), name == "slim jeans");
            assert_eq!(f.svg().matches("<polygon").count() - f.pattern.pieces.iter().map(|p| p.darts.len()).sum::<usize>(), f.pattern.pieces.len() + f.small.iter().map(|s| s.count).sum::<usize>());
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
            for x in &f.small {
                let (lo, hi) = x.outline.iter().fold((Vec2::MAX, Vec2::MIN), |a, q| (a.0.min(*q), a.1.max(*q)));
                let size = hi - lo;
                assert!(x.count > 0 && size.min_element() > 0.01 && size.max_element() < 1.2, "{} {}: {size}", g.name, x.name);
            }
            assert!(f.pattern.pieces.len() >= 2 && f.handles.len() >= 4, "{}: {} handles", g.name, f.handles.len());
        }
    }
}
