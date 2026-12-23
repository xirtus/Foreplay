// SPDX-License-Identifier: MPL-2.0
//! A vehicle opened up by hand, for a game: which piece is where, what may come off next, and the
//! pieces on their way out and back. The knowledge comes from [`crate::apart`] and the parts book;
//! this is the small part of it that is needed while playing, and it fits in a file.

use crate::apart::Apart;
use crate::model::Model;
use crate::train::Stock;
use crate::{carriage, engine, tender};
use bevy_math::{Affine3A, Vec3};
use foreplay_crumple::shape::ease;
use foreplay_crumple::strip::Strip;

/// One piece.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: String,
    /// What it takes to undo it; empty when it just lies there.
    pub tool: String,
    pub kg: f32,
    /// Its box where it belongs.
    pub lo: Vec3,
    pub hi: Vec3,
    /// The way out, from the piece `from`.
    pub away: Vec3,
    pub from: Option<u32>,
    /// What has to be off first.
    pub needs: Vec<u32>,
}

/// All pieces of a vehicle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bench {
    pub parts: Vec<Part>,
    /// Every piece once, the first off first.
    pub order: Vec<u32>,
}

/// Changes with the code that decides how a vehicle comes apart, for the names of files kept.
#[must_use]
pub fn bench_id() -> u64 {
    let all: [&[u8]; 3] = [include_bytes!("apart.rs"), include_bytes!("bench.rs"), include_bytes!("../../foreplay-crumple/src/strip/rules/rail.rs")];
    all.iter().flat_map(|b| b.iter()).fold(crate::lite::cook_id(), |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

impl Bench {
    /// Works out how `stock` comes apart. The model that comes with it has a bone for each piece
    /// and is laid out in full, so that light reaches what is inside; [`Bench::poses`] puts the
    /// pieces back from there.
    #[must_use]
    pub fn new(stock: Stock) -> (Self, Model) {
        let (book, model, pose) = match stock {
            Stock::Engine => { let e = engine::EngineSpec::moire(); let p = e.pose(0.0, 0.0); ("moire", e.opened(), p) }
            Stock::Tender => ("damask", stock.build(), tender::pose(0.0, [0.0; 2])),
            _ => ("damask", stock.build(), carriage::pose(0.0, [0.0; 2])),
        };
        let a = Apart::new(book, &model, &pose);
        let s = Strip::new(book, &a.pieces, &a.fixes);
        let mut turn = vec![0; a.pieces.len()];
        s.order.iter().enumerate().for_each(|(n, &k)| turn[k as usize] = n);
        let parts: Vec<Part> = a.pieces.iter().enumerate().map(|(k, p)| {
            let (lo, hi) = p.mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), q| (a.min(*q), b.max(*q)));
            let tool = s.undo(k as u32).into_iter().max_by_key(|u| u.1).map_or(String::new(), |(h, n)| if n > 1 { format!("{n} x {}", h.tool()) } else { h.tool() });
            let needs = s.cards[k].needs.iter().copied().filter(|&j| turn[j as usize] < turn[k]).collect();
            Part { name: p.name.clone(), tool, kg: p.mass, lo, hi, away: a.away[k], from: a.from[k], needs }
        }).collect();
        let b = Self { parts, order: s.order };
        let mut laid = a.drawn(&model, &b.places(|_| 1.0));
        laid.bones = std::iter::once("body".into()).chain(b.parts.iter().map(|p| p.name.clone())).collect();
        laid.placed.iter_mut().zip(&a.of).for_each(|(p, k)| p.bone = *k as u16 + 1);
        laid.doors.clear();
        (b, laid)
    }

    /// How far each piece stands from where it belongs, when it is this far on its way.
    #[must_use]
    pub fn places(&self, gone: impl Fn(usize) -> f32) -> Vec<Vec3> {
        (0..self.parts.len()).map(|k| {
            let (mut p, mut at) = (Vec3::ZERO, Some(k as u32));
            while let Some(j) = at {
                let q = &self.parts[j as usize];
                p += q.away * gone(j as usize);
                at = q.from;
            }
            p
        }).collect()
    }

    /// For files.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = vec![];
        let num = |o: &mut Vec<u8>, n: u32| o.extend(n.to_le_bytes());
        let list = |o: &mut Vec<u8>, l: &[u32]| { num(o, l.len() as u32); l.iter().for_each(|n| num(o, *n)); };
        num(&mut o, self.parts.len() as u32);
        for p in &self.parts {
            for s in [&p.name, &p.tool] {
                num(&mut o, s.len() as u32);
                o.extend(s.as_bytes());
            }
            for f in [p.lo, p.hi, p.away].iter().flat_map(|v| v.to_array()).chain([p.kg]) {
                o.extend(f.to_le_bytes());
            }
            num(&mut o, p.from.map_or(u32::MAX, |k| k));
            list(&mut o, &p.needs);
        }
        list(&mut o, &self.order);
        o
    }

    /// `None` for anything that is not a whole file.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        struct Read<'a>(&'a [u8]);
        impl<'a> Read<'a> {
            fn take(&mut self, n: usize) -> Option<&'a [u8]> {
                let (a, b) = self.0.split_at_checked(n)?;
                self.0 = b;
                Some(a)
            }
            fn num(&mut self) -> Option<u32> {
                Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
            }
            fn text(&mut self) -> Option<String> {
                let n = self.num()? as usize;
                String::from_utf8(self.take(n)?.to_vec()).ok()
            }
            fn list(&mut self) -> Option<Vec<u32>> {
                (0..self.num()?).map(|_| self.num()).collect()
            }
            fn vec(&mut self) -> Option<Vec3> {
                Some(Vec3::new(f32::from_bits(self.num()?), f32::from_bits(self.num()?), f32::from_bits(self.num()?)))
            }
        }
        let mut r = Read(b);
        let n = r.num()?;
        let parts = (0..n).map(|_| {
            let (name, tool) = (r.text()?, r.text()?);
            let (lo, hi, away, kg) = (r.vec()?, r.vec()?, r.vec()?, f32::from_bits(r.num()?));
            let from = r.num().map(|k| (k < n).then_some(k))?;
            Some(Part { name, tool, kg, lo, hi, away, from, needs: r.list()? })
        }).collect::<Option<Vec<_>>>()?;
        let order = r.list()?;
        let known = |l: &[u32]| l.iter().all(|k| *k < n);
        (r.0.is_empty() && order.len() == n as usize && known(&order) && parts.iter().all(|p| known(&p.needs))).then_some(Self { parts, order })
    }
}

/// Seconds a piece is on its way, and a whole vehicle at most.
const WAY: f32 = 0.9;
const WHOLE: f32 = 26.0;

/// The state of one vehicle that is being opened.
#[derive(Clone, Debug)]
pub struct Shop {
    pub off: Vec<bool>,
    /// How far each piece has come, 0 in its place, 1 out.
    gone: Vec<f32>,
    /// Everything is to come off, or to go back on, by itself.
    pub all: Option<bool>,
    /// Pieces due of that, and the next of them.
    due: f32,
}

impl Shop {
    #[must_use]
    pub fn new(b: &Bench) -> Self {
        Self { off: vec![false; b.parts.len()], gone: vec![0.0; b.parts.len()], all: None, due: 0.0 }
    }

    /// The piece that has to go first before `k` can come off, or back on.
    #[must_use]
    pub fn first(&self, b: &Bench, k: u32) -> Option<u32> {
        if self.off[k as usize] {
            // what could only come off after it goes back before it
            b.order.iter().rev().copied().find(|&j| self.off[j as usize] && b.parts[j as usize].needs.contains(&k))
        } else {
            b.parts[k as usize].needs.iter().copied().find(|&j| !self.off[j as usize])
        }
    }

    /// The piece to turn now on the way to `k`: itself, or the first of those in its way.
    #[must_use]
    pub fn towards(&self, b: &Bench, k: u32) -> u32 {
        let mut k = k;
        while let Some(j) = self.first(b, k) {
            k = j;
        }
        k
    }

    /// How many pieces still have to come off before `k` can.
    #[must_use]
    pub fn before(&self, b: &Bench, k: u32) -> usize {
        let (mut seen, mut todo, mut n) = (vec![false; b.parts.len()], vec![k], 0);
        while let Some(k) = todo.pop() {
            for &j in b.parts[k as usize].needs.iter().filter(|&&j| !self.off[j as usize]) {
                if !std::mem::replace(&mut seen[j as usize], true) {
                    n += 1;
                    todo.push(j);
                }
            }
        }
        n
    }

    /// Takes a piece off or puts it back.
    /// # Errors
    /// The piece that is in the way.
    pub fn turn(&mut self, b: &Bench, k: u32) -> Result<bool, u32> {
        if let Some(j) = self.first(b, k) {
            return Err(j);
        }
        self.all = None;
        self.off[k as usize] ^= true;
        Ok(self.off[k as usize])
    }

    /// Everything comes off in order, or goes back on.
    pub fn everything(&mut self, off: bool) {
        (self.all, self.due) = (Some(off), 0.0);
    }

    /// Nothing is off and nothing is moving.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.gone.iter().all(|g| *g <= 0.0) && self.off.iter().all(|o| !o)
    }

    pub fn step(&mut self, b: &Bench, dt: f32) {
        if let Some(off) = self.all {
            self.due += dt * b.order.len() as f32 / WHOLE;
            let n = self.due.floor();
            self.due -= n;
            let next = |s: &Self| {
                let mut l = b.order.iter().copied();
                if off { l.find(|&k| !s.off[k as usize]) } else { l.rfind(|&k| s.off[k as usize]) }
            };
            for _ in 0..n as usize {
                let Some(k) = next(self) else { self.all = None; break };
                self.off[k as usize] = off;
            }
        }
        for (g, o) in self.gone.iter_mut().zip(&self.off) {
            *g = (*g + if *o { dt } else { -dt } / WAY).clamp(0.0, 1.0);
        }
    }

    /// Where every piece stands, measured from where it belongs; the vehicle is lifted while its
    /// wheels are off, and that is in it.
    #[must_use]
    pub fn places(&self, b: &Bench) -> Vec<Vec3> {
        let mut p = b.places(|k| ease(0.0, 1.0, self.gone[k]));
        let low = b.parts.iter().zip(&p).map(|(q, p)| q.lo.y + p.y).fold(f32::MAX, f32::min);
        let rest = b.parts.iter().map(|q| q.lo.y).fold(f32::MAX, f32::min);
        p.iter_mut().for_each(|p| p.y += (rest - low).max(0.0));
        p
    }
}

/// The bones of the laid-out model for pieces that stand at `places`.
#[must_use]
pub fn poses(laid: &[Vec3], places: &[Vec3]) -> Vec<Affine3A> {
    std::iter::once(Affine3A::IDENTITY).chain(places.iter().zip(laid).map(|(p, l)| Affine3A::from_translation(*p - *l))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tender_is_opened_by_hand_and_closed_again() {
        let (b, laid) = Bench::new(Stock::Tender);
        assert_eq!(laid.bones.len(), b.parts.len() + 1);
        assert_eq!(Bench::from_bytes(&b.to_bytes()).as_ref(), Some(&b));
        assert!(Bench::from_bytes(&b.to_bytes()[..900]).is_none());
        let mut s = Shop::new(&b);
        let deck = b.parts.iter().position(|p| p.name == "tender deck").expect("a deck") as u32;
        assert!(s.turn(&b, deck).is_err(), "the tank stands on it");
        // whoever keeps at it gets it off
        let mut hand = s.clone();
        let before = hand.before(&b, deck);
        let n = (0..b.parts.len()).take_while(|_| { let k = hand.towards(&b, deck); hand.turn(&b, k).expect("free"); k != deck }).count();
        assert!(n > 3 && n == before && hand.off[deck as usize]);
        // by hand, one after the other
        for &k in &b.order {
            assert_eq!(s.turn(&b, k), Ok(true), "{}", b.parts[k as usize].name);
        }
        // and back by itself
        s.everything(false);
        for _ in 0..60 * 40 {
            s.step(&b, 1.0 / 60.0);
        }
        assert!(s.whole());
        assert!(s.places(&b).iter().all(|p| p.length() < 1e-4));
        // halfway through the wheels still stand on the rails
        s.everything(true);
        for _ in 0..60 * 20 {
            s.step(&b, 1.0 / 60.0);
        }
        let low = b.parts.iter().zip(s.places(&b)).map(|(q, p)| q.lo.y + p.y).fold(f32::MAX, f32::min);
        assert!(low.abs() < 0.2, "{low}");
        assert!(!s.whole());
    }
}
